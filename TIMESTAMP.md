# External timestamp (OpenTimestamps)

`MANIFEST.sha256` holds the SHA-256 of every file in the first snapshot, commit `a3bb9b6`. That includes `docs/ARTIFACTS.sha256`, which in turn hashes the checkpoints and data. On 2026-11-21 at about 07:07 UTC, `MANIFEST.sha256` was timestamped with OpenTimestamps through four public calendars:

- a.pool.opentimestamps.org
- b.pool.opentimestamps.org
- a.pool.eternitywall.com
- ots.btc.catallaxy.com

- **File:** `MANIFEST.sha256`
- **SHA-256 of the file:** `94fb1dff095276e6f0febcf7d77b8bf76f6cd49afc74d317bc902292d852262f`
- **Proof:** `MANIFEST.sha256.ots`

When the proof is first created, it only holds the calendars' pending commitments. A few hours later, once the calendars have anchored them in a Bitcoin block, the full Bitcoin attestation can be added with:

```bash
pip install opentimestamps-client
ots upgrade MANIFEST.sha256.ots     # adds the Bitcoin attestation
ots verify MANIFEST.sha256.ots      # checks it against MANIFEST.sha256
sha256sum -c MANIFEST.sha256        # checks the repository files against the manifest
```

`ots verify` needs a Bitcoin node or a block explorer to check the block header. Once verified, the proof shows that `MANIFEST.sha256`, and therefore every file it lists, existed no later than the time of that Bitcoin block.

Files added after the first snapshot are not covered by this proof. That includes this file and the `.ots` proof itself. Later snapshots get their own manifest and timestamp.
