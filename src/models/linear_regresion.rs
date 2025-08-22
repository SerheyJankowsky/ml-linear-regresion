pub struct LinearRegression<'a> {
    weight: f64,
    bias: f64,
    original_data: &'a Vec<(f64, f64)>,
    predictions: Vec<f64>,
}

impl<'a> LinearRegression<'a> {
    pub fn new(weight: f64, bias: f64, original_data: &'a Vec<(f64, f64)>) -> Self {
        LinearRegression {
            weight,
            bias,
            original_data,
            predictions: original_data.iter().map(|d| d.1).collect(),
        }
    }
}

impl<'a> LinearRegression<'a> {
    fn predict(&self, x: f64) -> f64 {
        self.weight * x + self.bias
    }

    fn get_x_mean(&self) -> f64 {
        self.original_data.iter().map(|(x, _)| x).sum::<f64>() / self.original_data.len() as f64
    }

    fn get_y_mean(&self) -> f64 {
        self.original_data.iter().map(|(_, y)| y).sum::<f64>() / self.original_data.len() as f64
    }

    fn get_x_std(&self, x_mean: f64) -> f64 {
        (self
            .original_data
            .iter()
            .map(|(x, _)| (x - x_mean).powi(2))
            .sum::<f64>()
            / self.original_data.len() as f64)
            .sqrt()
    }
    fn get_y_std(&self, y_mean: f64) -> f64 {
        (self
            .original_data
            .iter()
            .map(|(_, y)| (y - y_mean).powi(2))
            .sum::<f64>()
            / self.original_data.len() as f64)
            .sqrt()
    }

    fn normalize_data(&self) -> Vec<(f64, f64)> {
        let x_mean = self.get_x_mean();
        let y_mean = self.get_y_mean();
        let x_std = self.get_x_std(x_mean);
        let y_std = self.get_y_std(y_mean);

        let normalized: Vec<(f64, f64)> = self
            .original_data
            .iter()
            .map(|(x, y)| ((x - x_mean) / x_std, (y - y_mean) / y_std))
            .collect();

        normalized
    }

    pub fn get_denormilize_predict(&self, x: f64) -> f64 {
        let x_mean = self.get_x_mean();
        let x_std = self.get_x_std(x_mean);
        let y_mean = self.get_y_mean();
        let y_std = self.get_y_std(y_mean);

        let x_norm = (x - x_mean) / x_std; // нормализуем вход
        let y_norm = self.weight * x_norm + self.bias; // предсказание в нормализованном виде
        y_norm * y_std + y_mean
    }

    pub fn train(
        &mut self,
        learning_rate: f64,
        epochs: usize,
        min_delta: Option<f64>,
        patience: Option<usize>,
    ) {
        use crate::{algoritms::gradient_descent, math::loss};

        let normalized = self.normalize_data();
        let mut best_loss = f64::MAX;
        let mut epochs_without_improve = 0;
        for _ in 0..epochs {
            for (i, d) in normalized.iter().enumerate() {
                // let y = d[0];
                let x = d.0;
                let predict = self.predict(x);
                self.predictions[i] = predict;
            }

            if let (Some(min_delta), Some(patience)) = (min_delta, patience) {
                let current_loss = loss(
                    &self.predictions,
                    &normalized.iter().map(|d| d.1).collect::<Vec<f64>>(),
                );
                if best_loss - current_loss > min_delta {
                    best_loss = current_loss;
                    epochs_without_improve = 0;
                } else {
                    epochs_without_improve += 1;
                    if epochs_without_improve >= patience {
                        println!("Early stopping");
                        break;
                    }
                }
            }
            let original_x = normalized.iter().map(|d| d.0).collect::<Vec<f64>>();
            let original_y = normalized.iter().map(|d| d.1).collect::<Vec<f64>>();
            let (new_weight, new_bias) = gradient_descent(
                &self.predictions,
                &original_y,
                &original_x,
                self.weight,
                self.bias,
                learning_rate,
            );
            self.weight = new_weight;
            self.bias = new_bias;
        }
    }
}
