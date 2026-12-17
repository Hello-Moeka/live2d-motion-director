<#
.SYNOPSIS
    Live2D Motion Director 一键启动脚本（适配 Windows PowerShell 5.1 与中文路径）。
.DESCRIPTION
    自动设置 PYTHONUTF8=1 与 PYTHONPATH，避免 Windows Python 3.11 在含中文路径下读取 .pth 文件时触发 GBK 解码异常；
    支持同时启动 FastAPI 后端（默认 http://127.0.0.1:8000）与 Vite 前端工作台（默认 http://127.0.0.1:5173），
    也可通过 -BackendOnly 或 -FrontendOnly 单独启动。
.EXAMPLE
    .\start.ps1
    .\start.ps1 -BackendOnly -Reload
    .\start.ps1 -FrontendOnly
#>
[CmdletBinding()]
param(
    [switch]$BackendOnly,
    [switch]$FrontendOnly,
    [string]$BackendHost = "127.0.0.1",
    [int]$BackendPort = 8000,
    [int]$FrontendPort = 5173,
    [switch]$Reload
)

$ErrorActionPreference = "Stop"

if ($BackendOnly -and $FrontendOnly) {
    Write-Error "参数冲突：-BackendOnly 与 -FrontendOnly 不能同时指定。"
    exit 1
}

$RepoRoot = $PSScriptRoot
$BackendDir = Join-Path $RepoRoot "backend"
$BackendSrc = Join-Path $BackendDir "src"
$FrontendDir = Join-Path $RepoRoot "frontend"
$VenvPython = Join-Path $BackendDir ".venv\Scripts\python.exe"

# 关键环境变量：确保中文工作区路径下 Python UTF-8 模式与 src-layout 导入稳定
$env:PYTHONUTF8 = "1"
$env:PYTHONPATH = $BackendSrc
$env:LIVE2D_DIRECTOR_API_HOST = $BackendHost
$env:LIVE2D_DIRECTOR_API_PORT = "$BackendPort"
$env:VITE_BACKEND_URL = "http://${BackendHost}:${BackendPort}"

function Register-CudaDllPaths {
    $sitePackages = Join-Path $BackendDir ".venv\Lib\site-packages"
    if (-not (Test-Path $sitePackages)) {
        return
    }
    $extraDirs = @()
    $nvidiaRoot = Join-Path $sitePackages "nvidia"
    if (Test-Path $nvidiaRoot) {
        $nvidiaBins = Get-ChildItem -Path $nvidiaRoot -Directory -ErrorAction SilentlyContinue |
            ForEach-Object { Join-Path $_.FullName "bin" } |
            Where-Object { Test-Path $_ }
        if ($nvidiaBins) {
            $extraDirs += $nvidiaBins
        }
    }
    $torchLib = Join-Path $sitePackages "torch\lib"
    if (Test-Path $torchLib) {
        $extraDirs += $torchLib
    }
    if ($extraDirs.Count -gt 0) {
        $currentParts = ($env:PATH -split ";") | Where-Object { $_ }
        $toPrepend = $extraDirs | Where-Object { $currentParts -notcontains $_ }
        if ($toPrepend.Count -gt 0) {
            $env:PATH = ($toPrepend -join ";") + ";" + $env:PATH
        }
    }
}

function Assert-BackendReady {
    if (-not (Test-Path $VenvPython)) {
        Write-Host "[Backend] 未检测到 backend\.venv，正在尝试执行 uv sync --python 3.11 --extra dev ..." -ForegroundColor Yellow
        Push-Location $BackendDir
        try {
            uv sync --python 3.11 --extra dev
            if ($LASTEXITCODE -ne 0) {
                throw "uv sync 执行失败，请先确认已安装 uv 并具备 Python 3.11 环境。"
            }
        }
        finally {
            Pop-Location
        }
    }
    Register-CudaDllPaths
}

function Assert-FrontendReady {
    $nodeModules = Join-Path $FrontendDir "node_modules"
    if (-not (Test-Path $nodeModules)) {
        Write-Host "[Frontend] 未检测到 frontend\node_modules，正在执行 npm install ..." -ForegroundColor Yellow
        Push-Location $FrontendDir
        try {
            npm install
            if ($LASTEXITCODE -ne 0) {
                throw "npm install 执行失败，请先确认已安装 Node.js 与 npm。"
            }
        }
        finally {
            Pop-Location
        }
    }
}

$uvicornArgs = @(
    "-m", "uvicorn",
    "--app-dir", $BackendSrc,
    "live2d_director.api.main:app",
    "--host", $BackendHost,
    "--port", "$BackendPort"
)
if ($Reload) {
    $uvicornArgs += "--reload"
}

if ($BackendOnly) {
    Assert-BackendReady
    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host " Live2D Motion Director Backend 启动中" -ForegroundColor Cyan
    Write-Host " API 地址:  http://${BackendHost}:${BackendPort}" -ForegroundColor Green
    Write-Host " Swagger:   http://${BackendHost}:${BackendPort}/docs" -ForegroundColor Green
    Write-Host "============================================================" -ForegroundColor Cyan
    Push-Location $BackendDir
    try {
        & $VenvPython @uvicornArgs
    }
    finally {
        Pop-Location
    }
    exit $LASTEXITCODE
}

if ($FrontendOnly) {
    Assert-FrontendReady
    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host " Live2D Motion Director Frontend 启动中" -ForegroundColor Cyan
    Write-Host " 工作台地址: http://127.0.0.1:${FrontendPort}" -ForegroundColor Green
    Write-Host " 后端代理:   $env:VITE_BACKEND_URL" -ForegroundColor Green
    Write-Host "============================================================" -ForegroundColor Cyan
    Push-Location $FrontendDir
    try {
        npm run dev -- --host 127.0.0.1 --port $FrontendPort
    }
    finally {
        Pop-Location
    }
    exit $LASTEXITCODE
}

# 默认模式：并行启动后端与前端，按 Ctrl+C 时统一清理子进程
Assert-BackendReady
Assert-FrontendReady

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " Live2D Motion Director 本地工作台启动中" -ForegroundColor Cyan
Write-Host " 前端工作台: http://127.0.0.1:${FrontendPort}" -ForegroundColor Green
Write-Host " 后端 API:   http://${BackendHost}:${BackendPort}" -ForegroundColor Green
Write-Host " API 文档:   http://${BackendHost}:${BackendPort}/docs" -ForegroundColor Green
Write-Host " 按 Ctrl+C 停止全部服务" -ForegroundColor Yellow
Write-Host "============================================================" -ForegroundColor Cyan

$backendProc = $null
$frontendProc = $null

try {
    $backendProc = Start-Process -FilePath $VenvPython `
        -ArgumentList $uvicornArgs `
        -WorkingDirectory $BackendDir `
        -NoNewWindow `
        -PassThru

    $npmCmd = (Get-Command npm.cmd -ErrorAction SilentlyContinue).Source
    if (-not $npmCmd) {
        $npmCmd = (Get-Command npm -ErrorAction Stop).Source
    }
    $frontendArgs = @("run", "dev", "--", "--host", "127.0.0.1", "--port", "$FrontendPort")
    $frontendProc = Start-Process -FilePath $npmCmd `
        -ArgumentList $frontendArgs `
        -WorkingDirectory $FrontendDir `
        -NoNewWindow `
        -PassThru

    while (-not $backendProc.HasExited -and -not $frontendProc.HasExited) {
        Start-Sleep -Milliseconds 400
    }

    if ($backendProc.HasExited) {
        Write-Warning "后端进程已退出（退出码：$($backendProc.ExitCode)）。"
    }
    if ($frontendProc.HasExited) {
        Write-Warning "前端进程已退出（退出码：$($frontendProc.ExitCode)）。"
    }
}
finally {
    Write-Host "`n正在停止服务进程..." -ForegroundColor Yellow
    if ($frontendProc -and -not $frontendProc.HasExited) {
        & taskkill /PID $frontendProc.Id /T /F 2>$null | Out-Null
    }
    if ($backendProc -and -not $backendProc.HasExited) {
        & taskkill /PID $backendProc.Id /T /F 2>$null | Out-Null
    }
    Write-Host "全部服务已停止。" -ForegroundColor Green
}
