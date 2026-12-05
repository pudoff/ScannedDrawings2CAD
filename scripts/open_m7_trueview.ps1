param(
    [ValidateSet('D02-page-1','D03-page-1','D01-page-1','D09-page-1','D11-page-1','D11-page-2')][string]$CaseId='D02-page-1',
    [string]$ViewerPath,
    [string]$ReviewPackageRoot
)
$ErrorActionPreference='Stop'
$workspace=Split-Path $PSScriptRoot
if(-not $ViewerPath){
    $ViewerPath=Join-Path $workspace 'artifacts\m7-tv60\dwgviewr.exe'
    if(-not(Test-Path -LiteralPath $ViewerPath)){$ViewerPath=Join-Path $env:ProgramFiles 'Autodesk\DWG TrueView 2027 - English\dwgviewr.exe'}
}
if(-not $ReviewPackageRoot){$ReviewPackageRoot=Join-Path $workspace 'artifacts\unified-integration-v1\m7-final\trueview-recovery-v1\M7-TrueView-CAD03'}
$viewer=Get-Item -LiteralPath $ViewerPath
$version=$viewer.VersionInfo.FileVersion
$build=[regex]::Match($version,'R?(\d+)\.(\d+)\.(\d+)')
if(-not $build.Success -or [int]$build.Groups[1].Value -ne 26 -or [int]$build.Groups[3].Value -lt 60){throw 'Use a release DWG TrueView 2027 (R26 build 60 or later); bundled build 59 has expired.'}
$signature=Get-AuthenticodeSignature -LiteralPath $viewer.FullName
if($signature.Status -ne 'Valid' -or $signature.SignerCertificate.Subject -notmatch 'Autodesk'){throw 'Expected a valid Autodesk signature.'}
if([Diagnostics.Process]::GetProcessesByName('dwgviewr').Count){throw 'Close existing TrueView windows yourself before starting this separate review session.'}
$manifest=Get-Content -Encoding UTF8 (Join-Path $ReviewPackageRoot 'manifest.json') -Raw | ConvertFrom-Json
if($manifest.schema_version -ne 'M7-TrueView-review-kit/1.0'){throw 'Unknown review package.'}
$case=@($manifest.cases|Where-Object {$_.id -eq $CaseId})
if($case.Count -ne 1){throw 'Fixed case not found.'}
$entry=@($manifest.files|Where-Object {$_.path -eq $case[0].dxf})
if($entry.Count -ne 1){throw 'Fixed input SHA not found.'}
$relative=$entry[0].path
if([IO.Path]::IsPathRooted($relative) -or $relative -match '(^|[\\/])\.\.([\\/]|$)'){throw 'Unsafe input path.'}
$source=Join-Path $ReviewPackageRoot $relative
$sha=(Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash.ToLowerInvariant()
if($sha -ne $entry[0].sha256){throw 'Review DXF differs from the accepted fixed input.'}
$run=Join-Path $workspace ('artifacts\m7-trueview-manual\'+(Get-Date).ToString('yyyyMMdd-HHmmss')+'-'+[guid]::NewGuid().ToString('N').Substring(0,8))
New-Item -ItemType Directory -Force -Path $run | Out-Null
$inputCopy=Join-Path $run ($CaseId+'.dxf')
Copy-Item -LiteralPath $source -Destination $inputCopy
$app=$viewer.Directory.FullName
$support=(@('UserDataCache\en-us\Support','UserDataCache\Support','Support','Fonts','')|ForEach-Object {Join-Path $app $_}|Where-Object {Test-Path -LiteralPath $_ -PathType Container}) -join ';'
$arguments='"{0}" /nologo /s "{1}"' -f $inputCopy,$support
# This is explicitly an interactive review: no startup script, hidden window or assumed /p isolation.
$process=Start-Process -FilePath $viewer.FullName -ArgumentList $arguments -WorkingDirectory $app -WindowStyle Normal -PassThru
$proof=[ordered]@{
    schema_version='M7-TrueView-interactive-launch/1.0';case=$CaseId;pid=$process.Id;started_at=(Get-Date).ToString('o')
    viewer=$viewer.FullName;viewer_version=$version;signature=[string]$signature.Status;signer=$signature.SignerCertificate.Subject
    viewer_sha256=(Get-FileHash -LiteralPath $viewer.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    input=$inputCopy;input_sha256=$sha;source_unchanged=$true;CAD03='PENDING_INTERACTIVE_LAYER_CHECK'
    note='The launcher does not confirm visibility or switch layers. TrueView may initialize its usual current-user settings.'
}
[IO.File]::WriteAllText((Join-Path $run 'launch.json'),($proof|ConvertTo-Json -Depth 4),[Text.UTF8Encoding]::new($false))
Write-Output ('Opened '+$CaseId+' in '+$version+'. Review evidence: '+$run)
Write-Output 'Home > Layers > Layer Properties: turn THIN_GEOMETRY_DRAFT off, then on. Record both states and lineweight display.'
