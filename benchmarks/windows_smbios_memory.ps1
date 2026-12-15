param([switch]$SelfTest)

$ErrorActionPreference = 'Stop'

# DMTF DSP0134 v3.4 section 7.18: Type 17 offsets 0Ch size, 15h speed,
# 1Ch extended size, 20h configured speed, 54h/58h extended speeds.
# https://www.dmtf.org/sites/default/files/standards/documents/DSP0134_3.4.0.pdf
function Read-MemoryTable([byte[]]$Data, [int]$Major, [int]$Minor) {
    $records = [System.Collections.Generic.List[object]]::new()
    $position = 0
    $endFound = $false
    $empty = 0
    while ($position + 4 -le $Data.Length) {
        $type = [int]$Data[$position]
        $length = [int]$Data[$position + 1]
        if ($length -lt 4 -or $position + $length -gt $Data.Length) { throw 'Malformed SMBIOS formatted section' }
        if ($type -eq 17) {
            if ($length -lt 0x15) { throw 'Truncated SMBIOS memory device' }
            $size = [BitConverter]::ToUInt16($Data, $position + 0x0c)
            if ($size -eq 0) { $empty++ }
            else {
                $capacityBytes = $null
                if ($size -eq 0x7fff -and ($Major -gt 2 -or ($Major -eq 2 -and $Minor -ge 7))) {
                    if ($length -lt 0x20) { throw 'Missing SMBIOS extended memory size' }
                    $extendedSize = [BitConverter]::ToUInt32($Data, $position + 0x1c)
                    if (($extendedSize -band 0x80000000) -ne 0 -or $extendedSize -eq 0) { throw 'Invalid SMBIOS extended memory size' }
                    $capacityBytes = [uint64]$extendedSize * 1048576
                } elseif ($size -ne 0xffff) {
                    if (($size -band 0x8000) -ne 0) { $capacityBytes = [uint64]($size -band 0x7fff) * 1024 }
                    else { $capacityBytes = [uint64]$size * 1048576 }
                }
                $speeds = @{}
                $rawSpeeds = @{}
                foreach ($field in @(@('nominal_speed_mt_s', 0x15, 0x54), @('configured_speed_mt_s', 0x20, 0x58))) {
                    $name, $offset, $extendedOffset = $field
                    $speed = $null
                    $word = $null
                    if ($length -ge ($offset + 2)) {
                        $word = [BitConverter]::ToUInt16($Data, $position + $offset)
                        if ($word -eq 0xffff) {
                            if (($Major -lt 3 -or ($Major -eq 3 -and $Minor -lt 3)) -or $length -lt ($extendedOffset + 4)) { throw 'Missing SMBIOS extended speed' }
                            $extended = [BitConverter]::ToUInt32($Data, $position + $extendedOffset)
                            if (($extended -band 0x80000000) -ne 0 -or $extended -lt 65535) { throw 'Invalid SMBIOS extended speed' }
                            $speed = $extended
                        } elseif ($word -ne 0 -and ($Major -gt 3 -or ($Major -eq 3 -and $Minor -gt 0))) { $speed = $word }
                    }
                    $speeds[$name] = $speed
                    $rawSpeeds[$name] = $word
                }
                $records.Add([ordered]@{ capacity_bytes = $capacityBytes; nominal_speed_mt_s = $speeds.nominal_speed_mt_s;
                                          configured_speed_mt_s = $speeds.configured_speed_mt_s;
                                          nominal_speed_raw_word = $rawSpeeds.nominal_speed_mt_s;
                                          configured_speed_raw_word = $rawSpeeds.configured_speed_mt_s })
            }
        }
        $cursor = $position + $length
        while ($cursor + 1 -lt $Data.Length -and -not ($Data[$cursor] -eq 0 -and $Data[$cursor + 1] -eq 0)) { $cursor++ }
        if ($cursor + 1 -ge $Data.Length) { throw 'Missing SMBIOS string-set terminator' }
        $position = $cursor + 2
        if ($type -eq 127) {
            if ($length -ne 4) { throw 'Invalid SMBIOS end-of-table structure' }
            $endFound = $true
            break
        }
    }
    if (-not $endFound) { throw 'Missing SMBIOS end-of-table structure' }
    return [ordered]@{ schema = 'synapse-windows-smbios-memory/0.1'; smbios_version = "$Major.$Minor";
                       records = @($records.ToArray()); empty_socket_records = $empty;
                       limitations = @('Firmware declarations, not measured operating rates.',
                                       'Memory-device records do not establish channel topology.') }
}

if ($SelfTest) {
    $fixture = [byte[]]::new(0x22 + 2 + 6)
    $fixture[0] = 17; $fixture[1] = 0x22; $fixture[12] = 1
    $fixture[21] = 0x60; $fixture[22] = 0x09; $fixture[32] = 0xb8; $fixture[33] = 0x0b
    $fixture[0x24] = 127; $fixture[0x25] = 4
    $result = Read-MemoryTable $fixture 3 6
    if ($result.records.Count -ne 1 -or $result.records[0].nominal_speed_mt_s -ne 2400 -or
        $result.records[0].configured_speed_mt_s -ne 3000) { throw 'Synthetic self-test failed' }
    $old = Read-MemoryTable $fixture 3 0
    if ($null -ne $old.records[0].nominal_speed_mt_s -or $old.records[0].nominal_speed_raw_word -ne 2400) { throw 'Old-version self-test failed' }
    $oldFixture = [byte[]]$fixture.Clone()
    $oldFixture[12] = 0xff; $oldFixture[13] = 0x7f
    $oldSize = Read-MemoryTable $oldFixture 2 6
    if ($oldSize.records[0].capacity_bytes -ne (32767 * 1048576L)) { throw 'Historical size self-test failed' }
    $extendedFixture = [byte[]]::new(0x5c + 2 + 6)
    $extendedFixture[0] = 17; $extendedFixture[1] = 0x5c; $extendedFixture[12] = 1
    $extendedFixture[21] = 0xff; $extendedFixture[22] = 0xff
    $extendedFixture[0x54] = 0x00; $extendedFixture[0x55] = 0x00; $extendedFixture[0x56] = 0x01
    $extendedFixture[0x5e] = 127; $extendedFixture[0x5f] = 4
    $extendedResult = Read-MemoryTable $extendedFixture 3 3
    if ($extendedResult.records[0].nominal_speed_mt_s -ne 65536 -or $extendedResult.records[0].nominal_speed_raw_word -ne 65535) { throw 'Extended-speed self-test failed' }
    try { $null = Read-MemoryTable $extendedFixture 3 2; throw 'Old extended speed accepted' }
    catch { if ($_.Exception.Message -ne 'Missing SMBIOS extended speed') { throw } }
    $extendedFixture[0x57] = 0x80
    try { $null = Read-MemoryTable $extendedFixture 3 6; throw 'Reserved extended speed bit accepted' }
    catch { if ($_.Exception.Message -ne 'Invalid SMBIOS extended speed') { throw } }
    try { $null = Read-MemoryTable $fixture[0..($fixture.Length - 2)] 3 6; throw 'Truncation not rejected' }
    catch { if ($_.Exception.Message -ne 'Missing SMBIOS string-set terminator') { throw } }
    [ordered]@{ self_test = 'pass'; evidence = 'synthetic' } | ConvertTo-Json
} else {
    $table = Get-CimInstance -Namespace root/wmi -ClassName MSSmBios_RawSMBiosTables -ErrorAction Stop
    if (@($table).Count -ne 1 -or $null -eq $table.SMBiosData) { throw 'Exactly one SMBIOS table is required' }
    Read-MemoryTable ([byte[]]$table.SMBiosData) ([int]$table.SmbiosMajorVersion) ([int]$table.SmbiosMinorVersion) | ConvertTo-Json -Depth 5
}
