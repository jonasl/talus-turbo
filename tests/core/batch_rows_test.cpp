// CPU-only checks of a batch window's row layout (batch_rows.hpp), no GPU and no HIP/CUDA:
//   * batch_rows_error: it takes the valid layout and rejects the broken ones (a split group, out-of-range slots
//     and rows, a hand-off window wider than the hand-off buffers);
//   * batch_window_canonicalize: the sorted sorted-by-slot-ID form is what every rotation of one active set collapses onto
//     (the graph caches key on it), so the sort is (a) stable per group, (b) permutation-invariant on the groups,
//     (c) idempotent, and (d) carries tokens and positions with the rows they belong to.
#include "strata/core/batch_rows.hpp"

#include <algorithm>
#include <cstdio>
#include <initializer_list>
#include <numeric>
#include <utility>
#include <vector>

using strata::core::batch_rows_error;
using strata::core::batch_window_canonicalize;

namespace {

int failures = 0;
#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                            \
        }                                                                          \
    } while (0)

// A window as one vector of (slot, token, position) rows: token = 1000 * slot + row-in-group, position =
// 7 * slot + row-in-group, so a row's three fields always identify it and any drift between them shows up.
struct Window {
    std::vector<int> rows;
    std::vector<int32_t> tok;
    std::vector<int64_t> pos;

    Window(std::initializer_list<std::pair<int, int>> groups) { append(groups); }
    Window(const std::vector<std::pair<int, int>>& groups) { append(groups); }
    int size() const { return (int) rows.size(); }
    void canonicalize() { batch_window_canonicalize(rows.data(), tok.data(), pos.data(), size()); }
    // The window as per-row keys, for equality between windows whose rows are compared element-wise.
    std::vector<int64_t> keys() const {
        std::vector<int64_t> k((size_t) size());
        for (int t = 0; t < size(); ++t)
            k[(size_t) t] = ((int64_t) rows[(size_t) t] << 40) ^ ((int64_t) tok[(size_t) t] << 20) ^ pos[(size_t) t];
        return k;
    }

  private:
    void append(const std::pair<int, int>& g) {
        for (int r = 0; r < g.second; ++r) {
            rows.push_back(g.first);
            tok.push_back((int32_t) (1000 * g.first + r));
            pos.push_back((int64_t) (7 * g.first + r));
        }
    }
    template <class C>
    void append(const C& groups) {
        for (const std::pair<int, int>& g : groups) append(g);
    }
};

void error_gate() {
    const std::vector<int64_t> p{5, 6, 7, 8};
    const std::vector<int> good{1, 1, 2, 2};
    CHECK(batch_rows_error(good.data(), 4, p.data(), 3, 4, 0, false, 0) == nullptr);
    const std::vector<int> split{1, 2, 1, 2};  // slot 1's rows are not one group
    CHECK(batch_rows_error(split.data(), 4, p.data(), 3, 4, 0, false, 0) != nullptr);
    const std::vector<int> wide{0, 0, 0, 0};
    CHECK(batch_rows_error(wide.data(), 4, p.data(), 3, 3, 0, false, 0) != nullptr);  // S > max_t
    const std::vector<int64_t> skip{5, 7, 8, 9};  // a group whose positions are not consecutive
    CHECK(batch_rows_error(good.data(), 4, skip.data(), 3, 4, 0, false, 0) != nullptr);
    CHECK(batch_rows_error(good.data(), 4, p.data(), 2, 4, 0, false, 0) != nullptr);  // slot 2 out of range
    const std::vector<int> empty{};
    CHECK(batch_rows_error(empty.data(), 0, p.data(), 3, 4, 0, false, 0) != nullptr);
    // Hand-off: [hbase, hbase + S) must fit the hand-off buffers.
    CHECK(batch_rows_error(good.data(), 4, p.data(), 3, 8, 2, true, 5) != nullptr);
    CHECK(batch_rows_error(good.data(), 4, p.data(), 3, 8, 2, true, 6) == nullptr);
}

// (a) (d): rows, tokens and positions move together, groups stay contiguous and position-ascending, and the
// result passes the layout gate.
void canonical_carries_its_rows() {
    Window w{ {2, 3}, {0, 2}, {1, 1} };  // the rotation order a scheduler could hand us
    const Window before = w;
    w.canonicalize();
    CHECK(batch_rows_error(w.rows.data(), w.size(), w.pos.data(), 8, 64, 0, false, 0) == nullptr);
    CHECK(w.rows == std::vector<int>({0, 0, 1, 2, 2, 2}));
    for (int t = 0; t < w.size(); ++t) {  // every row is some original row, and every original row is present
        bool found = false;
        for (int u = 0; u < before.size() && !found; ++u)
            found = w.rows[(size_t) t] == before.rows[(size_t) u] && w.tok[(size_t) t] == before.tok[(size_t) u] &&
                    w.pos[(size_t) t] == before.pos[(size_t) u];
        CHECK(found);
    }
    for (int t = 1; t < w.size(); ++t)  // a group's rows keep their relative (ascending-position) order
        if (w.rows[(size_t) t] == w.rows[(size_t) t - 1])
            CHECK(w.pos[(size_t) t] == w.pos[(size_t) t - 1] + 1);
}

// (b): every permutation of the groups lands on one canonical window, and (c) that window is already sorted.
void canonical_is_the_unique_form() {
    // The kVerifyMaxTBase split over three active slots, handed out in every group order next_permutation gives.
    std::vector<std::pair<int, int>> groups{ {0, 3}, {1, 3}, {2, 2} };
    Window ref(groups);
    ref.canonicalize();
    do {
        Window w(groups);
        w.canonicalize();
        CHECK(w.keys() == ref.keys());  // one rotation, one layout: the graph key exists once per set now
        Window again = w;
        again.canonicalize();
        CHECK(again.keys() == w.keys());  // idempotent
    } while (std::next_permutation(groups.begin(), groups.end()));
}

// Degenerate shapes a window may take: one slot filling the window (no groups to move), a single row, and
// all-singleton groups (plain --batch, where canonicalizing is a plain sort of the slot IDs).
void canonical_degenerate() {
    Window solo{ {3, 8} };
    const Window solo_before = solo;
    solo.canonicalize();
    CHECK(solo.rows == solo_before.rows && solo.tok == solo_before.tok && solo.pos == solo_before.pos);
    Window one{ {5, 1} };
    one.canonicalize();
    CHECK(one.rows == std::vector<int>({5}));
    Window singles{ {6, 1}, {2, 1}, {4, 1} };
    singles.canonicalize();
    CHECK(singles.rows == std::vector<int>({2, 4, 6}));
    CHECK(singles.tok == std::vector<int32_t>({2000, 4000, 6000}));
}

}  // namespace

int main() {
    error_gate();
    canonical_carries_its_rows();
    canonical_is_the_unique_form();
    canonical_degenerate();
    std::printf("batch_rows_test: %d failures\n", failures);
    return failures == 0 ? 0 : 1;
}
