//! Actual original compressed fastText checkpoint smoke test on host CPU.
//! Does not claim broader semantic accuracy or Android device validation.
use fasttext_pure_rs::FastText;
use std::env;

fn main() {
    let args: Vec<String> = env::args().collect();
    assert!(args.len() == 3, "usage: check_original path_to_ftz sample_text");
    let model = FastText::load(&args[1]).expect("exact archived original FTZ must load");
    let predictions = model.predict(&args[2], 1, 0.0)
        .expect("original FTZ inference must run");
    let first = predictions.first().expect("prediction must not be empty");
    assert!(first.label.starts_with("__label__"), "expected original label");
    assert!(first.probability.is_finite() && first.probability >= 0.0
        && first.probability <= 1.0, "probability out of range");
    println!("REAL_FASTTEXT_E3_INFERENCE_PASS {} {}", first.label, first.probability);
}
