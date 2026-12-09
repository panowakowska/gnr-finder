# Builds a GNR Finder copy for colleagues: one folder with the program, the scripts, the current model, the marker
# template and its own Python (numpy, scipy, opencv, tifffile) - nothing to install - and zips it.
# Started by "Make distribution.bat". Output: ..\GNR Finder distribution\GNR Finder\ and GNR_Finder_<date>.zip
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path          # ...\sem_stitcher_gui
$root = Split-Path -Parent $here                                  # ...\SEM stitch script
$outRoot = Join-Path $root 'GNR Finder distribution'
$dist = Join-Path $outRoot 'GNR Finder'
$cache = Join-Path $here '_dist_cache'
$log = Join-Path $here 'dist_log.txt'
$done = Join-Path $here 'dist_done.txt'
$pyVersion = '3.13.1'
Remove-Item $done -ErrorAction SilentlyContinue
Start-Transcript -Path $log -Force | Out-Null
try {
    Write-Host "== 1/6 Building the program"
    Push-Location (Join-Path $here 'sem_gui')
    & cargo build --release
    if ($LASTEXITCODE -ne 0) { throw 'cargo build failed (is GNR Finder still open? close it and try again)' }
    Pop-Location

    Write-Host "== 2/6 Copying the program, scripts, model, marker template"
    if (Test-Path $dist) { Remove-Item $dist -Recurse -Force }
    New-Item -ItemType Directory -Force -Path $dist | Out-Null
    Copy-Item (Join-Path $here 'sem_gui\target\release\sem_stitch_gui.exe') (Join-Path $dist 'GNR Finder.exe')
    foreach ($f in 'stitch_sem.py', 'gnr_compare.py', 'gnr_ml.py', 'gnr_manual.py', 'even_brightness.py') { Copy-Item (Join-Path $here $f) $dist }
    if (Test-Path (Join-Path $here 'gnr_model.json')) {
        Copy-Item (Join-Path $here 'gnr_model.json') $dist
        # kept unchanged, so every colleague can go back to the model the program came with
        Copy-Item (Join-Path $here 'gnr_model.json') (Join-Path $dist 'gnr_model_original.json')
    }
    Copy-Item (Join-Path $here 'Restore earlier GNR model.bat') $dist
    $guide = Join-Path $here 'GNR Finder - machine learning guide.pdf'
    if (Test-Path $guide) { Copy-Item $guide $dist }
    $tmpl = Join-Path $root 'marker_template.png'
    if (-not (Test-Path $tmpl)) { $tmpl = Join-Path $here 'marker_template.png' }
    Copy-Item $tmpl (Join-Path $dist 'marker_template.png')
    Copy-Item (Join-Path $here 'README colleagues.txt') (Join-Path $dist 'README.txt')

    # shared learning folder: the one set in this GNR Finder (Learning card), so all colleagues learn together
    $shared = ''
    $settings = Join-Path $here 'sem_gui\target\release\sem_gui_settings.txt'
    if (Test-Path $settings) {
        $line = Get-Content $settings | Where-Object { $_ -like 'shared=*' } | Select-Object -First 1
        if ($line) { $shared = $line.Substring(7).Trim() }
    }
    $txt = @(
        '# Shared learning folder for GNR Finder (first line that is not a comment).',
        '# Everyone using this folder trains one common model from all G / X decisions and corrected ends.',
        '# Leave empty to learn only on your own computer. Can also be changed in GNR Finder (left panel, "Learning").',
        $shared)
    [System.IO.File]::WriteAllLines((Join-Path $dist 'shared_folder.txt'), [string[]]$txt, (New-Object System.Text.UTF8Encoding($false)))
    if ($shared) { Write-Host "   shared learning folder: $shared" } else { Write-Host "   no shared learning folder set (each colleague learns alone until one is set)" }

    # training data that comes with the program: the reviews of this computer's results folder (the model was trained
    # on them) + any colleague's training sets collected in sem_stitcher_gui\training_sets\
    $tsDir = Join-Path $dist 'training_sets'
    New-Item -ItemType Directory -Force -Path $tsDir | Out-Null
    $sets = @()
    if (Test-Path $settings) {
        $outLine = Get-Content $settings | Where-Object { $_ -like 'out=*' } | Select-Object -First 1
        if ($outLine) { $sets += Join-Path $outLine.Substring(4).Trim() 'compare\ml_training_set.json' }
    }
    $collected = Join-Path $here 'training_sets'
    if (Test-Path $collected) { $sets += (Get-ChildItem $collected -Filter '*.json' | ForEach-Object { $_.FullName }) }
    $n = 0
    foreach ($f in $sets) {
        if (-not (Test-Path $f)) { continue }
        $name = (Get-Content $f -Raw | ConvertFrom-Json).name
        if (-not $name) { $name = [IO.Path]::GetFileName($f) }
        Copy-Item $f (Join-Path $tsDir $name) -Force
        $n++
    }
    Write-Host "   training sets included: $n"

    Write-Host "== 3/6 Python $pyVersion with numpy, scipy, opencv, tifffile"
    $py = Join-Path $cache 'python'
    if (-not (Test-Path (Join-Path $py 'ready.txt'))) {
        if (Test-Path $py) { Remove-Item $py -Recurse -Force }
        New-Item -ItemType Directory -Force -Path $py | Out-Null
        $zip = Join-Path $cache "python-$pyVersion-embed-amd64.zip"
        if (-not (Test-Path $zip)) {
            Invoke-WebRequest "https://www.python.org/ftp/python/$pyVersion/python-$pyVersion-embed-amd64.zip" -OutFile $zip
        }
        Expand-Archive $zip -DestinationPath $py -Force
        # the embedded Python only searches the paths in its ._pth file: its own zip, site-packages and the program
        # folder one level up (where the scripts are)
        $pth = Get-ChildItem $py -Filter 'python*._pth' | Select-Object -First 1
        $zipName = (Get-ChildItem $py -Filter 'python*.zip' | Select-Object -First 1).Name
        Set-Content -Path $pth.FullName -Value @($zipName, '.', '..', 'Lib\site-packages', 'import site') -Encoding ASCII
        $getpip = Join-Path $cache 'get-pip.py'
        if (-not (Test-Path $getpip)) { Invoke-WebRequest 'https://bootstrap.pypa.io/get-pip.py' -OutFile $getpip }
        & (Join-Path $py 'python.exe') $getpip --no-warn-script-location
        if ($LASTEXITCODE -ne 0) { throw 'pip could not be installed into the bundled Python' }
        & (Join-Path $py 'python.exe') -m pip install --no-warn-script-location numpy scipy opencv-python-headless tifffile
        if ($LASTEXITCODE -ne 0) { throw 'the Python packages could not be installed' }
        Set-Content -Path (Join-Path $py 'ready.txt') -Value 'ok'
    }
    Copy-Item $py (Join-Path $dist 'python') -Recurse
    Remove-Item (Join-Path $dist 'python\ready.txt') -ErrorAction SilentlyContinue
    Get-ChildItem (Join-Path $dist 'python') -Recurse -Filter '*.whl' | Remove-Item -Force   # left over by pip

    Write-Host "== 4/6 Checking that the bundled Python can run the scripts"
    Push-Location $dist
    & (Join-Path $dist 'python\python.exe') -c "import numpy, scipy, cv2, tifffile, stitch_sem, gnr_compare, gnr_ml, gnr_manual; print('imports ok: numpy', numpy.__version__, 'opencv', cv2.__version__)"
    if ($LASTEXITCODE -ne 0) { throw 'the bundled Python cannot run the scripts' }
    Pop-Location
    Remove-Item (Join-Path $dist '__pycache__') -Recurse -Force -ErrorAction SilentlyContinue

    Write-Host "== 5/6 Zipping"
    $zipOut = Join-Path $outRoot ("GNR_Finder_" + (Get-Date -Format 'yyyy-MM-dd') + '.zip')
    if (Test-Path $zipOut) { Remove-Item $zipOut -Force }
    Compress-Archive -Path $dist -DestinationPath $zipOut -CompressionLevel Optimal
    $mb = [math]::Round((Get-Item $zipOut).Length / 1MB)
    Write-Host "== 6/6 Done: $zipOut ($mb MB)"
    Set-Content -Path $done -Value "DONE`n$zipOut"
}
catch {
    Write-Host "FAILED: $_"
    Set-Content -Path $done -Value "FAILED`n$_"
}
finally {
    Stop-Transcript | Out-Null
}
