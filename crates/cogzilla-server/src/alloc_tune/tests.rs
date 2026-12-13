use super::*;

#[test]
fn pre_main_constructor_sets_expected_options() {
    if std::env::var_os("MIMALLOC_PURGE_DELAY").is_none() {
        // SAFETY: `mi_option_get` is safe to call for valid option discriminants.
        assert_eq!(
            unsafe { mi_option_get(MI_OPTION_PURGE_DELAY) },
            PURGE_DELAY_MS
        );
    }
    if std::env::var_os("MIMALLOC_ARENA_EAGER_COMMIT").is_none() {
        assert_eq!(unsafe { mi_option_get(MI_OPTION_ARENA_EAGER_COMMIT) }, 0);
    }
}

#[test]
fn configure_mimalloc_defaults_sets_expected_options() {
    configure_mimalloc_defaults();
    if std::env::var_os("MIMALLOC_PURGE_DELAY").is_none() {
        // SAFETY: `mi_option_get` is safe to call for valid option discriminants.
        assert_eq!(
            unsafe { mi_option_get(MI_OPTION_PURGE_DELAY) },
            PURGE_DELAY_MS
        );
    }
    if std::env::var_os("MIMALLOC_ARENA_EAGER_COMMIT").is_none() {
        assert_eq!(unsafe { mi_option_get(MI_OPTION_ARENA_EAGER_COMMIT) }, 0);
    }
}

#[test]
fn configure_mimalloc_defaults_is_idempotent() {
    configure_mimalloc_defaults();
    configure_mimalloc_defaults();
    if std::env::var_os("MIMALLOC_PURGE_DELAY").is_none() {
        // SAFETY: `mi_option_get` is safe to call for valid option discriminants.
        assert_eq!(
            unsafe { mi_option_get(MI_OPTION_PURGE_DELAY) },
            PURGE_DELAY_MS
        );
    }
    if std::env::var_os("MIMALLOC_ARENA_EAGER_COMMIT").is_none() {
        assert_eq!(unsafe { mi_option_get(MI_OPTION_ARENA_EAGER_COMMIT) }, 0);
    }
}

#[test]
fn mimalloc_option_discriminants_match_abi() {
    assert_eq!(MI_OPTION_ARENA_EAGER_COMMIT, 4);
    assert_eq!(MI_OPTION_PURGE_DELAY, 15);
}
