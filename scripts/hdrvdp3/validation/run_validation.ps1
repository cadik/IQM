param(
 [Parameter(Mandatory=$true)][string]$Dataset,
 [Parameter(Mandatory=$true)][string]$Official,
 [Parameter(Mandatory=$true)][string]$Mex,
 [Parameter(Mandatory=$true)][string]$Exe,
 [Parameter(Mandatory=$true)][string]$Runtime,
 [Parameter(Mandatory=$true)][string]$Octave,
 [Parameter(Mandatory=$true)][string]$Python,
 [Parameter(Mandatory=$true)][string]$Output,
 [int]$MaxCases=1
)
$ErrorActionPreference='Stop'
foreach ($n in @('Dataset','Official','Mex','Exe','Runtime','Octave','Python')) { Set-Variable -Name $n -Value (Resolve-Path -LiteralPath (Get-Variable $n -ValueOnly)).Path }
$Output=$ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Output)
if(Test-Path $Output){throw 'Use a fresh output directory'}
if($MaxCases -lt 0){throw 'Invalid MaxCases'}
$ffmpeg=(Get-Command ffmpeg.exe).Source
$env:MAP_MEX=$Mex
$octRoot=Split-Path (Split-Path (Split-Path $Octave -Parent) -Parent) -Parent
$env:PATH=(Join-Path $octRoot 'usr/bin')+';'+$env:PATH
if(!(Test-Path (Join-Path $Mex 'gaussian_columns.mex'))){throw 'Missing Gaussian MEX'}
& $Python -c 'import numpy'
if($LASTEXITCODE -ne 0){throw 'NumPy unavailable'}
$cases=@(Import-Csv (Join-Path $PSScriptRoot 'validated_cases.csv'))
if($cases.Count -ne 513){throw 'Unexpected manifest'}
if($MaxCases -gt 0){$cases=@($cases | Select-Object -First $MaxCases)}
foreach($c in $cases){foreach($n in @($c.reference,$c.test)){if(!(Test-Path (Join-Path $Dataset $n))){throw "Missing video: $n"}}}
New-Item -ItemType Directory $Output | Out-Null
$results=@()
function Invoke-Logged($program,$arguments,$log){
 $old=$ErrorActionPreference; $ErrorActionPreference='Continue'
 try { & $program @arguments 2>&1 | Out-File -FilePath $log -Encoding utf8; $code=$LASTEXITCODE } finally {$ErrorActionPreference=$old}
 return $code
}
foreach($c in $cases){
 $dir=Join-Path $Output $c.case_id; New-Item -ItemType Directory $dir | Out-Null
 $rp=Join-Path $dir 'reference.png'; $tp=Join-Path $dir 'test.png'; $gpu=Join-Path $dir 'gpu'; $ref=Join-Path $dir 'reference'
 $status='FAIL'; $reason=''
 try {
  foreach($item in @(@{v=$c.reference;i=$c.reference_frame;p=$rp},@{v=$c.test;i=$c.test_frame;p=$tp})){
   & $ffmpeg -hide_banner -nostdin -y -loglevel error -i (Join-Path $Dataset $item.v) -map 0:v:0 -vf "select=eq(n\,$($item.i))" -fps_mode passthrough -frames:v 1 -pix_fmt rgb48be $item.p
   if($LASTEXITCODE -ne 0 -or !(Test-Path $item.p)){throw 'Decode failed'}
  }
  $argsGpu=@('--method','HDRVDP3','--input',$tp,'--ref',$rp,'--hdrvdp3-profile','live-full-gpu','--hdrvdp3-encoding','pq-bt2020-rgb16','--hdrvdp3-runtime',$Runtime,'--hdrvdp3-ppd',$c.ppd,'--hdrvdp3-export',$gpu,'--enable-validation')
  Push-Location (Split-Path $Runtime -Parent)
  try {$code=Invoke-Logged $Exe $argsGpu "$dir/gpu.log"} finally {Pop-Location}
  if($code -ne 0){throw 'GPU execution failed'}
  $log=Get-Content "$dir/gpu.log" -Raw
  if($log -match '(?im)\[(ERROR|WARNING|WARN)\]|Validation Error|Validation Warning|VUID-' -or $log -notmatch '(?i)validation.{0,30}(ON|enabled)'){throw 'Vulkan validation failed or unconfirmed'}
  $scope=@(Get-ChildItem $gpu -Recurse -Filter quality_execution_scope.txt -File)
  if($scope.Count -ne 1){throw 'Missing scope'}
  $s=Get-Content $scope[0].FullName -Raw
  foreach($entry in @('resident_quality_path=1','production_mode=1','cpu_fft_provider_created=0','cpu_quality_evaluator_calls=0','cpu_pooling=0','cpu_final_score_mapping=0','sp0_host_readbacks=0','mutual_host_readbacks=0')){if($s -notmatch ('(?m)^'+[regex]::Escape($entry)+'\s*$')){throw "Scope violation: $entry"}}
  $code=Invoke-Logged $Octave @('--no-gui','--quiet',(Join-Path $PSScriptRoot 'export_quality_reference.m'),$Official,$rp,$tp,$ref,$c.ppd) "$dir/reference.log"
  if($code -ne 0 -or (Get-Content "$dir/reference.log" -Raw) -notmatch 'QUALITY REFERENCE EXPORT COMPLETE'){throw 'Reference failed'}
  $code=Invoke-Logged $Python @((Join-Path $PSScriptRoot 'compare_final.py'),$gpu,$ref,"$dir/comparison.json",$c.reference_width,$c.reference_height) "$dir/comparison.log"
  if($code -ne 0){throw "Comparator exit $code"}
  $status='PASS'
 } catch {$reason=$_.Exception.Message}
 $results += [pscustomobject]@{case_id=$c.case_id;status=$status;reason=$reason}
 $results | Export-Csv "$Output/results.csv" -NoTypeInformation
 Write-Host "$($c.case_id): $status $reason"
}
$results | Format-Table -AutoSize
if(@($results | Where-Object status -ne 'PASS').Count){exit 2}