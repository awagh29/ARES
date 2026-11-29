param([string]$Distribution = 'Ubuntu-24.04')
$ErrorActionPreference = 'Stop'
$installed = (& wsl.exe --list --quiet | Out-String).Replace([string][char]0, [string]'')
if ($installed -notmatch ('(?m)^' + [regex]::Escape($Distribution) + '\s*$')) {
    & wsl.exe --install --distribution $Distribution --no-launch
    if ($LASTEXITCODE -ne 0) { throw 'WSL installation failed. Complete any requested Windows restart, then rerun.' }
}
$installerWindowsPath = (Join-Path $PSScriptRoot 'setup_ros2_ubuntu.sh').Replace('\', '/')
$linuxInstaller = (& wsl.exe -d $Distribution -u root --exec wslpath -u $installerWindowsPath | Out-String).Trim()
if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($linuxInstaller)) {
    throw 'Could not access the checkout from Ubuntu. Check the mounted drive and rerun.'
}
& wsl.exe -d $Distribution -u root --exec bash $linuxInstaller
if ($LASTEXITCODE -ne 0) { throw 'Ubuntu package setup failed; inspect the package-manager output above.' }
Write-Host "Ready. Runtime commands use: wsl -d $Distribution -u ares"
