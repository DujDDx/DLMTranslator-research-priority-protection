# External timestamp (OpenTimestamps)

`MANIFEST.sha256` holds the SHA-256 of every file in the first snapshot, commit `a3bb9b6`. That includes `docs/ARTIFACTS.sha256`, which in turn hashes the checkpoints and data. On 2026-11-21 at about 07:07 UTC, `MANIFEST.sha256` was timestamped with OpenTimestamps through four public calendars:

- a.pool.opentimestamps.org
- b.pool.opentimestamps.org
- a.pool.eternitywall.com
- ots.btc.catallaxy.com

- **File:** `MANIFEST.sha256`
- **SHA-256 of the file:** `94fb1dff095276e6f0febcf7d77b8bf76f6cd49afc74d317bc902292d852262f`
- **Proof:** `MANIFEST.sha256.ots`

## Status: complete (Bitcoin-anchored)

`MANIFEST.sha256.ots` now holds a Bitcoin attestation:

- **Bitcoin block:** 976869
- **Block hash:** `0000000000000000000098c4032d53acde3dd2638c6a8800b8166477d3f76875`
- **Block time:** 2026-11-21 07:46:25 UTC
- **Merkle root:** `67fd2fdd82bb6b54706519b84511d63cc5a7a3b1e4186288c7fce7827a0f3cb9`. It matches the value in the proof (`ots info MANIFEST.sha256.ots`). Checked against mempool.space.

`MANIFEST.sha256`, and so every file and artifact hash it lists, existed no later than 2026-11-21 07:46:25 UTC.

## How it was made

When the proof was first created, it only holds the calendars' pending commitments. Once the calendars had anchored them in a Bitcoin block, the full attestation was added with `ots upgrade`. To check it yourself:

```bash
pip install opentimestamps-client
ots upgrade MANIFEST.sha256.ots     # adds the Bitcoin attestation
ots verify MANIFEST.sha256.ots      # checks it against MANIFEST.sha256
sha256sum -c MANIFEST.sha256        # checks the repository files against the manifest
```

`ots verify` needs a Bitcoin node or a block explorer to check the block header. Once verified, the proof shows that `MANIFEST.sha256`, and therefore every file it lists, existed no later than the time of that Bitcoin block.

Files added after the first snapshot are not covered by this proof. That includes this file and the `.ots` proof itself. Later snapshots get their own manifest and timestamp.
