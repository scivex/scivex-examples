use scivex::stats::survival::{kaplan_meier, log_rank_test, SurvivalRecord, median_survival_time};

fn main() {
    println!("=== Survival Analysis ===\n");

    // Treatment group: longer survival times
    let treatment: Vec<SurvivalRecord<f64>> = vec![
        SurvivalRecord { time: 6.0, event: true },
        SurvivalRecord { time: 7.0, event: true },
        SurvivalRecord { time: 10.0, event: false },  // censored
        SurvivalRecord { time: 15.0, event: true },
        SurvivalRecord { time: 19.0, event: true },
        SurvivalRecord { time: 25.0, event: false },  // censored
        SurvivalRecord { time: 30.0, event: true },
        SurvivalRecord { time: 35.0, event: true },
        SurvivalRecord { time: 40.0, event: false },  // censored
        SurvivalRecord { time: 45.0, event: true },
    ];

    // Control group: shorter survival times
    let control: Vec<SurvivalRecord<f64>> = vec![
        SurvivalRecord { time: 1.0, event: true },
        SurvivalRecord { time: 3.0, event: true },
        SurvivalRecord { time: 5.0, event: true },
        SurvivalRecord { time: 8.0, event: false },  // censored
        SurvivalRecord { time: 10.0, event: true },
        SurvivalRecord { time: 12.0, event: true },
        SurvivalRecord { time: 14.0, event: true },
        SurvivalRecord { time: 18.0, event: true },
        SurvivalRecord { time: 20.0, event: false },  // censored
        SurvivalRecord { time: 22.0, event: true },
    ];

    // 1. Kaplan-Meier for treatment group
    println!("--- Kaplan-Meier: Treatment Group ---");
    let km_treat = kaplan_meier(&treatment).unwrap();
    println!("  Time | Survival | At Risk | Events");
    for i in 0..km_treat.times.len().min(6) {
        println!("  {:4.0}  |  {:.4}  |   {:2}    |   {}",
            km_treat.times[i], km_treat.survival_prob[i],
            km_treat.at_risk[i], km_treat.events[i]);
    }
    if let Some(median) = median_survival_time(&km_treat) {
        println!("  Median survival: {:.1}", median);
    }

    // 2. Kaplan-Meier for control group
    println!("\n--- Kaplan-Meier: Control Group ---");
    let km_ctrl = kaplan_meier(&control).unwrap();
    println!("  Time | Survival | At Risk | Events");
    for i in 0..km_ctrl.times.len().min(6) {
        println!("  {:4.0}  |  {:.4}  |   {:2}    |   {}",
            km_ctrl.times[i], km_ctrl.survival_prob[i],
            km_ctrl.at_risk[i], km_ctrl.events[i]);
    }
    if let Some(median) = median_survival_time(&km_ctrl) {
        println!("  Median survival: {:.1}", median);
    }

    // 3. Log-rank test: are the survival curves different?
    println!("\n--- Log-Rank Test ---");
    let lr = log_rank_test(&treatment, &control).unwrap();
    println!("  Chi-squared statistic: {:.4}", lr.statistic);
    println!("  p-value:               {:.4}", lr.p_value);
    println!("  Significant at α=0.05: {}", lr.p_value < 0.05);
}
