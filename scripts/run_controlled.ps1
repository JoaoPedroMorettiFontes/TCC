# Executa a bateria principal de experimentos do cenário controlado.
# Uso: powershell -ExecutionPolicy Bypass -File scripts/run_controlled.ps1
$ErrorActionPreference = "Stop"

$configs = @(
    "experiments/configs/controlled_baseline.yaml",
    "experiments/configs/controlled_isolation_random.yaml",
    "experiments/configs/controlled_isolation_active.yaml",
    "experiments/configs/controlled_isolation_full_negative.yaml",
    "experiments/configs/controlled_isolation_dp.yaml",
    "experiments/configs/controlled_isolation_he.yaml"
)

foreach ($cfg in $configs) {
    Write-Host "==> $cfg"
    python -m experiments.runner --config $cfg
}
