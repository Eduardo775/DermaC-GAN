# =============================================================================
# Cola de entrenamientos de DermaSPADE-ADA con reanudación automática
# Uso:  .\entrenar_cola.ps1                  (usa experimentos.txt)
#       .\entrenar_cola.ps1 -Cola otra.txt
#
# Para cada línea de la cola:
#   - si runs_gan\<nombre>\summary.json existe, la ejecución ya terminó y se omite;
#   - si no, lanza train_gan.py con --resume auto: empieza desde cero o continúa desde
#     el último checkpoint completo (por ejemplo, después de un corte de luz).
# Si Python termina por un error inesperado, reintenta hasta -MaxReintentos veces.
# Se detiene sin reintentar si hay pérdidas no finitas (código 3), configuración
# incompatible con el checkpoint (4) o interrupción con Ctrl+C (130).
# Solo puede haber una cola en ejecución a la vez.
# =============================================================================
param([string]$Cola = "experimentos.txt", [int]$MaxReintentos = 3, [int]$EsperaSeg = 60, [string]$Python = "")
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$PY = if ($Python) { $Python } else { Join-Path $PSScriptRoot ".venv\Scripts\python.exe" }
New-Item -ItemType Directory -Force runs_gan | Out-Null
$LOG = Join-Path $PSScriptRoot "runs_gan\cola_log.txt"

function Nota($t, $color = "Cyan") {
    $l = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $t
    Write-Host $l -ForegroundColor $color
    Add-Content -Path $LOG -Value $l -Encoding UTF8
}

$mutex = New-Object System.Threading.Mutex($false, "Local\DermaSPADE_ADA_cola")
if (-not $mutex.WaitOne(0)) { Write-Host "Ya hay una cola en ejecución en esta sesión; no se inicia otra." -ForegroundColor Yellow; exit 0 }

try {
    if (-not (Test-Path $PY)) { Nota "No existe $PY. Ejecuta antes preparar_windows.ps1." "Red"; exit 1 }
    $host.UI.RawUI.WindowTitle = "DermaSPADE-ADA · cola de entrenamiento"
    $lineas = Get-Content $Cola -Encoding UTF8 | Where-Object { $_.Trim() -and -not $_.Trim().StartsWith("#") }
    Nota "Cola '$Cola' con $($lineas.Count) ejecuciones."
    foreach ($l in $lineas) {
        $partes = $l -split "\|", 2
        if ($partes.Count -ne 2) { Nota "Línea mal formada (falta '|'): $l" "Red"; exit 1 }
        $nombre = $partes[0].Trim()
        $argumentos = $partes[1].Trim() -split "\s+" | Where-Object { $_ }
        $dir = Join-Path "runs_gan" $nombre
        if (Test-Path (Join-Path $dir "summary.json")) { Nota "$nombre ya terminó; se omite." "DarkGray"; continue }
        New-Item -ItemType Directory -Force $dir | Out-Null
        $consola = Join-Path $dir "consola.txt"
        $intento = 0
        while ($true) {
            $intento++
            Nota "$nombre · intento $intento · python train_gan.py $($argumentos -join ' ') --out-dir runs_gan/$nombre --resume auto"
            & $PY train_gan.py @argumentos --out-dir "runs_gan/$nombre" --resume auto 2>&1 | ForEach-Object {
                $t = "$_"; Write-Host $t; Add-Content -Path $consola -Value $t -Encoding UTF8
            }
            $codigo = $LASTEXITCODE
            if ($codigo -eq 0 -and (Test-Path (Join-Path $dir "summary.json"))) { Nota "$nombre terminó correctamente." "Green"; break }
            switch ($codigo) {
                3   { Nota "$nombre se detuvo por una pérdida no finita (código 3). Revisa runs_gan\$nombre antes de continuar." "Red"; exit 3 }
                4   { Nota "${nombre}: los argumentos no coinciden con su checkpoint (código 4). Corrige experimentos.txt o usa otra carpeta." "Red"; exit 4 }
                130 { Nota "Interrumpido por el usuario (latest.pt guardado). La cola se detiene." "Yellow"; exit 130 }
            }
            if ($intento -ge $MaxReintentos) { Nota "$nombre falló $intento veces (último código $codigo). La cola se detiene; revisa $consola." "Red"; exit 1 }
            Nota "$nombre terminó con código $codigo; se reintenta en $EsperaSeg s (reanuda desde el último checkpoint)." "Yellow"
            Start-Sleep -Seconds $EsperaSeg
        }
    }
    Nota "Cola completa." "Green"
}
finally { $mutex.ReleaseMutex() | Out-Null }
