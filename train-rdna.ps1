param(
    [Parameter(Mandatory=$true)][string]$BioComputeRoot,
    [string]$BuildDir,
    [string]$Run = "rdna-runs/sinclair-v05",
    [ValidateSet("reference","fp32","mixed","v31-fp32","v31-mixed")][string]$Profile = "fp32",
    [int]$Steps = 100,
    [int]$Microbatch = 2,
    [int]$BudgetMiB = 5120,
    [string]$Device = "auto",
    [string]$Resume,
    [switch]$Build,
    [switch]$FetchCorpus
)
$ErrorActionPreference = "Stop"
function Invoke-Checked {
    param([string]$Exe,[string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Exe failed with exit code $LASTEXITCODE" }
}
Push-Location $PSScriptRoot
try {
    $BioComputeRoot = (Resolve-Path $BioComputeRoot).Path
    if (!$BuildDir) { $BuildDir = Join-Path $BioComputeRoot "build" }
    $BuildDir = [System.IO.Path]::GetFullPath($BuildDir)
    $Run = [System.IO.Path]::GetFullPath($Run)
    if ($Resume) { $Resume = (Resolve-Path $Resume).Path }
    $Py = (Get-Command python -ErrorAction Stop).Source
    Invoke-Checked $Py @("-m","pip","install","-r","requirements-rdna.txt")
    if ($Build) {
        Invoke-Checked "cmake" @("-S",$BioComputeRoot,"-B",$BuildDir)
        Invoke-Checked "cmake" @("--build",$BuildDir,"--config","Release","--parallel","4")
    }
    Invoke-Checked $Py @("src/train_rdna.py","info","--biocompute",$BioComputeRoot,"--build",$BuildDir)
    if (!(Test-Path (Join-Path $Run "manifest.json"))) {
        if ($Resume) { throw "Resume requires an existing prepared run." }
        if ($FetchCorpus) {
            if (!(Test-Path "data/open-sources-raw.txt")) {
                Invoke-Checked $Py @("data/fetch_open_sources.py")
            }
            if (!(Test-Path "data/corpus_train_e002.txt") -or !(Test-Path "data/corpus_val_e002.txt")) {
                Invoke-Checked $Py @("data/build_corpus.py","--textbook","data/open-sources-raw.txt","--textbook-name","open-sources","--target-chars","5000000","--out-suffix","_e002","--mechanisms")
            }
        }
        Invoke-Checked $Py @("src/train_rdna.py","prepare","--config","configs/sinclair-v0.5.yaml","--run",$Run)
    }
    $Arguments = @("src/train_rdna.py","train","--run",$Run,"--biocompute",$BioComputeRoot,"--build",$BuildDir,
                   "--profile",$Profile,"--steps","$Steps","--microbatch","$Microbatch","--budget-mib","$BudgetMiB","--device",$Device)
    if ($Resume) { $Arguments += @("--resume",$Resume) }
    Invoke-Checked $Py $Arguments
} finally {
    Pop-Location
}
