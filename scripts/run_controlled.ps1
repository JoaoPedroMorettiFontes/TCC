# Executa a bateria principal de experimentos do cenário controlado.
# Uso: powershell -ExecutionPolicy Bypass -File scripts/run_controlled.ps1
$ErrorActionPreference = "Stop"

$configs = @(
    "controlled_baseline",
    "controlled_isolation_random",
    "controlled_isolation_active",
    "controlled_isolation_full_negative",
    "controlled_isolation_dp",
    "controlled_isolation_he"
)

foreach ($cfg in $configs) {
    Write-Host "==> $cfg"
    python -m experiments.runner --config $cfg
}
