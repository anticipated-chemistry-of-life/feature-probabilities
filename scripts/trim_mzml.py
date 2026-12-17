"""Cut an mzML to a retention-time window, copying each spectrum verbatim.

Usage: uv run python scripts/trim_mzml.py SOURCE.mzML LO_S HI_S OUT.mzML

Keeps every `<spectrum>` whose scan start time lies in [LO_S, HI_S] seconds,
unchanged. Rewrites only the `spectrumList` count and drops the `indexedmzML`
wrapper, offset index and chromatograms. Builds the trimmed test fixtures in
`tests/fixtures/` (see `tests/test_sirius_annotate_integration.py`).
"""

import re
import sys
from pathlib import Path


def main() -> None:
    source, lo, hi, out = (
        Path(sys.argv[1]),
        float(sys.argv[2]),
        float(sys.argv[3]),
        Path(sys.argv[4]),
    )
    text = source.read_text(encoding="utf-8")
    list_start = text.index("<spectrumList")
    list_open_end = text.index(">", list_start) + 1
    spectra = re.findall(
        r"[ \t]*<spectrum .*?</spectrum>\n",
        text[list_open_end : text.index("</spectrumList>")],
        re.DOTALL,
    )
    kept, ms1 = [], 0
    for spectrum in spectra:
        match = re.search(
            r'name="scan start time" value="([^"]+)"[^>]*unitName="(\w+)"', spectrum
        )
        seconds = float(match[1]) * (60 if match[2] == "minute" else 1)
        if lo <= seconds <= hi:
            kept.append(spectrum)
            # MS2 spectra carry a userParam "ms level" 1 in their isolation
            # window, so the level is read from the cvParam MS:1000511 only.
            ms1 += 'accession="MS:1000511" name="ms level" value="1"' in spectrum
    list_open = re.sub(
        r'count="\d+"', f'count="{len(kept)}"', text[list_start:list_open_end], count=1
    )
    out.write_text(
        '<?xml version="1.0" encoding="utf-8"?>\n'
        + text[text.index("<mzML ") : list_start]
        + list_open
        + "\n"
        + "".join(kept)
        + "      </spectrumList>\n    </run>\n  </mzML>\n",
        encoding="utf-8",
    )
    print(f"MS1={ms1} MS2={len(kept) - ms1} total={len(kept)}")


if __name__ == "__main__":
    main()
