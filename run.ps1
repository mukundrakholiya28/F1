<#
.SYNOPSIS
    F1 MLOps Race Prediction Pipeline PowerShell Wrapper.
.DESCRIPTION
    Provides a Windows-friendly alternative to the Makefile for running the F1 MLOps pipeline stages.
.EXAMPLE
    .\run.ps1 -Command Ingest -StartYear 2026 -EndYear 2026 -Round "1-7"
.EXAMPLE
    .\run.ps1 -Command Predict -Year 2026 -Round 7
#>

param (
    [Parameter(Mandatory=$true)]
    [ValidateSet("Install", "Ingest", "Features", "TrainQualy", "TrainRace", "TrainAll", "Predict", "Orchestrate", "Clean")]
    [string]$Command,

    [int]$Year = 2026,
    [string]$Round = "1-7",
    [int]$StartYear = 2026,
    [int]$EndYear = 2026,
    [string]$Session
)

Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host " F1 MLOps Pipeline Command: $Command" -ForegroundColor Cyan
Write-Host "======================================================================" -ForegroundColor Cyan

switch ($Command) {
    "Install" {
        Write-Host "Installing dependencies..." -ForegroundColor Yellow
        pip install -r requirements.txt
    }
    "Ingest" {
        Write-Host "Ingesting data..." -ForegroundColor Yellow
        $argsList = @("ingest", "--start-year", $StartYear, "--end-year", $EndYear)
        if ($Round) { $argsList += @("--round", $Round) }
        if ($Session) { $argsList += @("--session", $Session) }
        python main.py $argsList
    }
    "Features" {
        Write-Host "Extracting features..." -ForegroundColor Yellow
        python main.py extract-features --start-year 2021 --end-year 2026
    }
    "TrainQualy" {
        Write-Host "Training Qualifying Model (Model 1)..." -ForegroundColor Yellow
        python main.py train-qualy
    }
    "TrainRace" {
        Write-Host "Training Race Model (Model 2)..." -ForegroundColor Yellow
        python main.py train-race
    }
    "TrainAll" {
        Write-Host "Training both Models..." -ForegroundColor Yellow
        python main.py train-qualy
        python main.py train-race
    }
    "Predict" {
        Write-Host "Running Predictions for Year $Year Round $Round..." -ForegroundColor Yellow
        python main.py predict --year $Year --round $Round
    }
    "Orchestrate" {
        Write-Host "Starting Calendar Orchestrator for Year $Year..." -ForegroundColor Yellow
        python main.py orchestrate --year $Year
    }
    "Clean" {
        Write-Host "Cleaning cache and python artifacts..." -ForegroundColor Yellow
        Get-ChildItem -Path . -Filter "__pycache__" -Recurse | Remove-Item -Force -Recurse
        Write-Host "Cleanup complete." -ForegroundColor Green
    }
}

Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host " Command $Command completed." -ForegroundColor Green
Write-Host "======================================================================" -ForegroundColor Cyan
