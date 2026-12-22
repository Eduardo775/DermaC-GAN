<#
Ejecuta en orden las tareas de un archivo de lista (por omisión, faseC.txt).
Formato de cada línea:  NOMBRE | argumentos de python
  - Las líneas vacías y las que empiezan con # se ignoran.
  - Una tarea se omite si su carpeta --out-dir ya contiene summary.json o
    generation.json; train_clf.py omite por sí mismo las ejecuciones terminadas.
    Si algo se interrumpe, basta con volver a lanzar el script.
  - Una tarea que todavía contiene XXXX (valor por definir) no se ejecuta.
  - Si una tarea falla, se registra y se continúa con la siguiente.
Registro: logs/<nombre de la lista>.log

Uso (desde la carpeta del proyecto, con el entorno activado):
  .\ejecutar_lista.ps1                 # usa faseC.txt
  .\ejecutar_lista.ps1 -Lista sinteticas.txt
  .\ejecutar_lista.ps1 -Lista faseD_cantidad.txt
  .\ejecutar_lista.ps1 -Lista faseD_componentes.txt
  .\ejecutar_lista.ps1 -Lista ablacion_B3F_generadores.txt
#>
param([string]$Lista = "faseC.txt")

$ErrorActionPreference = "Continue"
if (-not (Test-Path $Lista)) { Write-Host "No se encontró $Lista" -ForegroundColor Red; exit 1 }
New-Item -ItemType Directory -Force -Path logs | Out-Null
$log = "logs\" + [IO.Path]::GetFileNameWithoutExtension($Lista) + ".log"
function Log($msg) { $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg; Write-Host $line; Add-Content -Path $log -Value $line -Encoding UTF8 }

$tareas = Get-Content $Lista -Encoding UTF8 | Where-Object { $_.Trim() -and -not $_.TrimStart().StartsWith("#") }
Log "=== Inicio de $Lista ($($tareas.Count) tareas) ==="
$fallas = @()
foreach ($t in $tareas) {
    $partes = $t -split "\|", 2
    if ($partes.Count -lt 2) { Log "[aviso] Línea sin '|': $t"; continue }
    $nombre = $partes[0].Trim()
    $args_ = $partes[1].Trim() -split "\s+"
    if ($partes[1] -match "XXXX") { Log "[pendiente] $nombre (reemplace XXXX por la cantidad de M_A)"; $fallas += $nombre; continue }
    $m = [regex]::Match($partes[1], "--out-dir\s+(\S+)")
    if ($m.Success) {
        $od = $m.Groups[1].Value
        if ((Test-Path (Join-Path $od "summary.json")) -or (Test-Path (Join-Path $od "generation.json"))) {
            Log "[omitida] $nombre (ya terminada)"; continue
        }
    }
    Log "[inicio] $nombre"
    $t0 = Get-Date
    & python @args_
    $code = $LASTEXITCODE
    $min = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
    if ($code -eq 0) { Log "[ok] $nombre ($min min)" }
    else { Log "[error] $nombre terminó con código $code ($min min)"; $fallas += $nombre }
}
if ($fallas.Count) { Log "=== Fin con errores en: $($fallas -join ', ') ===" } else { Log "=== Fin: todas las tareas terminaron ===" }
