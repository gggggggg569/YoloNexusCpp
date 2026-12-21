$root = Split-Path -Parent $PSScriptRoot
$files = Get-ChildItem "$root/src", "$root/tests" -Recurse -File -Include *.cpp, *.hpp, *.h
($files | ForEach-Object { [IO.File]::ReadAllLines($_.FullName).Length } | Measure-Object -Sum).Sum
