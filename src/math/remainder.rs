pub fn remainder(predicted: &[f64], actuals: &[f64]) -> Vec<f64> {
    predicted.iter().zip(actuals).map(|(p, a)| p - a).collect()
}