//! Thin CLI entrypoint delegating NemoChonk serving into `talus_model::nemochonk::serve`.

pub fn run(argv: &[String]) -> i32 {
    talus_model::nemochonk::serve::run(argv, crate::parse_ids_arg)
}
