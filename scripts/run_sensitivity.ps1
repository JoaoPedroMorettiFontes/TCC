# Análise de sensibilidade: escala de ruído de DP, número de rodadas (atenuação
# multi-rodada do ruído) e estabilidade entre sementes.
# Uso: powershell -ExecutionPolicy Bypass -File scripts/run_sensitivity.ps1
$ErrorActionPreference = "Stop"

# Escala de ruído de DP sobre a agenda ativa de pares (P fixa, posto completo)
foreach ($noise in @("0.002", "0.01", "0.05")) {
    Write-Host "==> DP noise_scale=$noise"
    python -m experiments.runner --config experiments/configs/controlled_isolation_active.yaml `
        --set experiment.name=dp_noise_$noise `
        --set defense.name=dp_local `
        --set defense.dp.noise_scale=$noise
}

# Atenuação multi-rodada: mesma escala de ruído, agenda de pares repetida
foreach ($rounds in @("20", "40")) {
    Write-Host "==> DP atenuação: rounds=$rounds"
    python -m experiments.runner --config experiments/configs/controlled_isolation_active.yaml `
        --set experiment.name=dp_attenuation_rounds_$rounds `
        --set defense.name=dp_local `
        --set defense.dp.noise_scale=0.01 `
        --set training.rounds=$rounds
}

# Estabilidade entre sementes (composição aleatória)
foreach ($seed in @("1", "2", "3")) {
    Write-Host "==> semente $seed"
    python -m experiments.runner --config experiments/configs/controlled_isolation_random.yaml `
        --set experiment.seed=$seed
}
