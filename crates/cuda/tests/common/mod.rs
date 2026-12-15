// f32::max and f64::max silently discard NaNs in otherwise finite reductions.
#[track_caller]
pub fn finite_max<T: Copy + PartialOrd + Into<f64>>(max: T, value: T) -> T {
    assert!(value.into().is_finite(), "non-finite comparison value");
    if value > max { value } else { max }
}
