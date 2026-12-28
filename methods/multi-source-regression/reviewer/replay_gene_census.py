"""Rebuild the published Gate 1 census from the canonical CMsiRNAdb bulk export.

This optional offline check reads one file, writes only to a temporary directory,
and never enters the simulation or model-fitting code paths.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stage5_eval.run_exp2_graph_resistance_and_s0s2_support import run_part_2a_gene_census
from stage5_top_tier import train_cmsirnadb_modgnn_protocol as protocol

BULK = "CMsiRNA_data_update.tsv"
DIGEST = "dfddf5c7829a036029a59e822dc4faa73cded9c8ec6aafe1a74361c43831722b"
CENSUS = "cmsirnadb_13genes_cycle_rank.csv"


def read_census(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bulk", type=Path)
    args = parser.parse_args()
    data = args.bulk.read_bytes()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise SystemExit("Expected the complete CMsiRNAdb export with SHA-256 " + DIGEST)
    with TemporaryDirectory() as tmp:
        # The historical loader also reads nearby per-gene files. Isolate the bulk.
        folder = Path(tmp)
        path = folder / BULK
        path.write_bytes(data)
        del data
        with path.open(encoding="utf-8-sig", newline="") as handle:
            records = csv.DictReader(handle, delimiter="\t")
            n_records = 0
            times = []
            for record in records:
                n_records += 1
                if record["ID"].strip() == "014-04-06-04905-3m-XXX-95.52":
                    times.append(record["Time_of_administration"].strip())
            n_lines = records.line_num

        rows = protocol.load_cmsirnadb_merged(folder)
        gene = [r for r in rows if r["Target_Gene"].strip() == "PNPLA3"]
        dosed = [r for r in gene if r["patent_ID"].strip() and
                 protocol.norm_conc_nm(r["Concentration"])[0]]
        missing = sum(not r["Concentration"].strip() for r in gene)
        negative = sum(protocol.parse_float(r["Inhibition"]) < 0 for r in dosed)
        cells = {(r["patent_ID"].strip(), protocol.norm_conc_nm(r["Concentration"])[0])
                 for r in dosed}
        counts = (n_lines, n_records, len(rows), len(gene), missing, len(dosed), negative, len(cells))
        if counts != (43468, 43153, 43078, 11896, 1696, 10200, 1740, 30) or times != ["8 days", "22 days"]:
            raise SystemExit(f"Supplementary Note S1.1 mismatch: {counts}, times={times}")
        run_part_2a_gene_census(rows, protocol, folder)
        observed = read_census(folder / CENSUS)
        expected = read_census(ROOT / "stage5_eval" / CENSUS)
        if observed != expected or len(observed) != 28:
            raise SystemExit(f"Rebuilt census differs from {CENSUS}")
        print(f"Bulk SHA-256 verified. {n_lines:,} lines including header, "
              f"{n_records:,} records, {len(rows):,} IDs.")
        print(f"PNPLA3: {len(gene):,} IDs - {missing:,} missing doses = {len(dosed):,} "
              f"observations ({negative:,} negative), {len(cells)} distinct cells.")
        print("All 28 census rows matched, including both PNPLA3 dose definitions.")


if __name__ == "__main__":
    main()
