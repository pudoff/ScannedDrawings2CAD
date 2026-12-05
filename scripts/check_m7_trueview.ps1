param(
    [Parameter(Mandatory=$true)][string]$PackageRoot,
    [string]$ViewerPath=(Join-Path $env:ProgramFiles 'Autodesk\DWG TrueView 2027 - English\dwgviewr.exe'),
    [string]$OutputRoot
)
$ErrorActionPreference='Stop'
$package=(Resolve-Path -LiteralPath $PackageRoot).Path
if(-not $OutputRoot){$OutputRoot=Join-Path $package 'results'}
$run=Join-Path $OutputRoot ((Get-Date).ToString('yyyyMMdd-HHmmss')+'-'+[guid]::NewGuid().ToString('N').Substring(0,8))
New-Item -ItemType Directory -Force -Path $run | Out-Null
$proof=[ordered]@{
    schema_version='M7-TrueView-preflight/1.0';checked_at=(Get-Date).ToString('o')
    package_integrity='PENDING';viewer_ready=$false;CAD03='PENDING_VISUAL_CHECK'
    viewer_path=$ViewerPath;files=@();note='This preflight never marks CAD-03 PASS and never installs software.'
}
$exitCode=2
try {
    $manifest=Get-Content -Encoding UTF8 (Join-Path $package 'manifest.json') -Raw | ConvertFrom-Json
    if($manifest.schema_version -ne 'M7-TrueView-review-kit/1.0'){throw 'Unknown review package.'}
    if(@($manifest.cases).Count -ne 6){throw 'Expected exactly six fixed CAD pages.'}
    $prefix=$package.TrimEnd('\','/')+[IO.Path]::DirectorySeparatorChar
    foreach($row in $manifest.files){
        if([IO.Path]::IsPathRooted($row.path) -or $row.path -match '(^|[\\/])\.\.([\\/]|$)'){throw 'Unsafe package path.'}
        $path=[IO.Path]::GetFullPath((Join-Path $package $row.path))
        if(-not $path.StartsWith($prefix,[StringComparison]::OrdinalIgnoreCase)){throw 'Package path escapes root.'}
        $item=Get-Item -LiteralPath $path
        if(($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0){throw 'Linked review input.'}
        $actual=(Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
        if($item.Length -ne $row.bytes -or $actual -ne $row.sha256){throw ('Review input differs: '+$row.path)}
        $proof.files+=@{path=$row.path;sha256=$actual;bytes=$item.Length}
    }
    $proof.package_integrity='PASS'
    $proof.numerical_profile_sha256=$manifest.Windows_numerical_profile_sha256
    if(-not(Test-Path -LiteralPath $ViewerPath -PathType Leaf)){
        $proof.blocker='TrueView executable is not installed at the supplied path.'
    }else{
        $item=Get-Item -LiteralPath $ViewerPath
        $proof.viewer_file_version=$item.VersionInfo.FileVersion
        $proof.viewer_exe_sha256=(Get-FileHash -LiteralPath $ViewerPath -Algorithm SHA256).Hash.ToLowerInvariant()
        $build=[regex]::Match($item.VersionInfo.FileVersion,'R?(\d+)\.(\d+)\.(\d+)')
        if(-not $build.Success -or [int]$build.Groups[1].Value -ne 26){
            $proof.blocker='CAD-03 requires actual DWG TrueView 2027 (R26).'
        }elseif([int]$build.Groups[3].Value -lt 60){
            $proof.blocker='Old bundled R26 build. Autodesk lists release builds X.60 or later; current machine showed an expired pre-release.'
        }else{
            $signature=Get-AuthenticodeSignature -LiteralPath $ViewerPath
            $proof.signature_status=[string]$signature.Status
            $proof.signer=if($signature.SignerCertificate){$signature.SignerCertificate.Subject}else{$null}
            if($signature.Status -ne 'Valid' -or $proof.signer -notmatch 'Autodesk'){
                $proof.blocker='Expected a valid Autodesk signature. Do not execute an unverified replacement.'
            }else{
                $proof.viewer_ready=$true
                $proof.next_step='Open the six DXF copies in TrueView; record visibility, fonts, layer toggles and lineweight display with screenshots. See README.md.'
                $exitCode=0
            }
        }
    }
}catch{
    $proof.package_integrity='FAIL';$proof.error=$_.Exception.Message;$exitCode=1
}finally{
    $json=$proof | ConvertTo-Json -Depth 8
    [IO.File]::WriteAllText((Join-Path $run 'preflight.json'),$json,[Text.UTF8Encoding]::new($false))
    Write-Output $json
    Write-Output ('Evidence directory: '+$run)
}
exit $exitCode
