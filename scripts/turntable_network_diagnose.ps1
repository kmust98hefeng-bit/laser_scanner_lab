<#
Read local wired-adapter state only. No IP changes, scans or motion commands.
This diagnoses the connection; it is not a turntable motion driver.
#>
[CmdletBinding()]
param(
    [string]$AdapterName = '以太网',
    [string]$OutputRoot = (Join-Path $PSScriptRoot '../results/turntable_network')
)

$ErrorActionPreference = 'Stop'
$report = [ordered]@{
    schema_version = 1
    started_utc = [DateTime]::UtcNow.ToString('o')
    requested_adapter = $AdapterName
    operations = @('local_adapter_query', 'local_address_query', 'local_neighbor_cache_query', 'local_statistics_query')
    motion_commands_sent = 0
    peer_identity = 'unverified'
    protocol = 'unverified'
    queries = [ordered]@{}
}

function Save-Query {
    param([string]$Name, [scriptblock]$Query)
    try {
        $report.queries[$Name] = @{ status = 'ok'; data = @(& $Query) }
    } catch {
        $report.queries[$Name] = @{ status = 'error'; data = @(); error = $_.Exception.Message }
    }
}

Save-Query 'adapter' {
    Get-NetAdapter -Name $AdapterName -ErrorAction Stop |
        Select-Object Name, InterfaceDescription, Status, LinkSpeed, MacAddress, ifIndex
}
Save-Query 'addresses' {
    Get-NetIPAddress -InterfaceAlias $AdapterName -ErrorAction Stop |
        Select-Object IPAddress, PrefixLength, AddressState, AddressFamily
}
Save-Query 'neighbors' {
    Get-NetNeighbor -InterfaceAlias $AdapterName -ErrorAction Stop |
        Select-Object IPAddress, LinkLayerAddress, State, AddressFamily
}
Save-Query 'statistics' {
    Get-NetAdapterStatistics -Name $AdapterName -ErrorAction Stop |
        Select-Object ReceivedBytes, SentBytes, ReceivedUnicastPackets,
            ReceivedMulticastPackets, ReceivedBroadcastPackets
}

$queryErrors = @($report.queries.Values | Where-Object { $_.status -eq 'error' })
$report['status'] = if ($queryErrors.Count) { 'partial_or_failed' } else { 'local_queries_complete' }
$report['finished_utc'] = [DateTime]::UtcNow.ToString('o')
$report['interpretation'] = @(
    'Link up does not identify the peer or its application protocol.',
    'An empty neighbor cache does not rule out Ethernet or a static IP on a different subnet.',
    'EtherCAT, if confirmed by the manufacturer, needs a suitable master and device description, not an assumed TCP port.'
)
$null = New-Item -ItemType Directory -Path $OutputRoot -Force
$runId = [DateTime]::UtcNow.ToString('yyyyMMdd_HHmmss_fff') + '_' + [Guid]::NewGuid().ToString('N').Substring(0, 8)
$reportPath = Join-Path $OutputRoot ($runId + '.json')
$json = $report | ConvertTo-Json -Depth 8
$stream = [IO.File]::Open($reportPath, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write)
try {
    $bytes = [Text.Encoding]::UTF8.GetBytes($json)
    $stream.Write($bytes, 0, $bytes.Length)
} finally {
    $stream.Dispose()
}
Write-Output $json
Write-Output ('Report: ' + [IO.Path]::GetFullPath($reportPath))
if ($queryErrors.Count) { exit 1 }
