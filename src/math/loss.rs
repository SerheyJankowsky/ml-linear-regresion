pub fn loss(predicted: &[f64], actual: &[f64]) -> f64 {
    1.0 / predicted.len() as f64
        * (predicted
            .iter()
            .zip(actual)
            .map(|(i, t)| (i - t).powi(2))
            .sum::<f64>())
}
