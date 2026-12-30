# Mindfall™, MongrelKV™, and MongrelDB™ Trademark Policy

**Mindfall™**, **MongrelKV™**, **MongrelDB™**, and their associated logos are trademarks of **VisorCraft** (`https://visorcraft.com`).

## 1. Relationship to Open-Source, Data, and Model Licenses

In this repository (`visorcraft-papers`):

- **Code** (benchmark harnesses, Rust adapters, reproduction, figure, and build scripts in `MongrelDB_paper/` and `MongrelKV_paper/`) is dual-licensed under **`MIT OR Apache-2.0`** ([`LICENSE-MIT`](LICENSE-MIT), [`LICENSE-APACHE`](LICENSE-APACHE)).
- **Paper Text, Figures, Benchmark Results, Summaries, and Per-Question Traces** (LaTeX, PDFs, `MongrelKV_paper/RESULTS*.md`, `results*.json`, `per_question/`, and `mongreldb_paper_results_v1.tar.gz`) are licensed under **Creative Commons Attribution 4.0 International (CC BY 4.0)** ([`LICENSE-CC-BY-4.0`](LICENSE-CC-BY-4.0)).
- **Model Release Assets (`paper-artifacts-v1`):** Bolt E4B & Cascade 3 LoRA adapters are licensed under **OpenMDW-1.1** ([`LICENSE-OPENMDW-1.1.txt`](LICENSE-OPENMDW-1.1.txt)) with NVIDIA notices preserved; Qwen4-35B-A3B LoRA adapters (`Qwen/Qwen4-35B-A3B`, Apache-2.0) and the Mindfall P2 dense retriever (`BAAI/bge-base-en-v1.5`, MIT) are licensed under **Apache-2.0** ([`LICENSE-APACHE`](LICENSE-APACHE), see [`MongrelKV_paper/NOTICE`](MongrelKV_paper/NOTICE)).

Those licenses govern copyright, patent, and data/model rights; they do **not** grant permission to use the **Mindfall**, **MongrelKV**, or **MongrelDB** names, trade names, service marks, or logos (see Apache License 2.0, Section 6, and CC BY 4.0, Section 2(b)(2)).

This policy explains how you may use these trademarks without prior written permission and when you must obtain permission from VisorCraft.

## 2. Permitted Uses (No Written Permission Required)

You may use the **Mindfall**, **MongrelKV**, and **MongrelDB** word marks without prior written permission in the following ways, provided your use is truthful, non-misleading, and does not imply endorsement or affiliation by VisorCraft:

1. **Descriptive, Academic, and Nominative References:** Truthfully referencing or citing Mindfall, MongrelKV, or MongrelDB in research papers, benchmarks, documentation, software, or articles — for example, *"reproduced from VisorCraft Papers"*, *"built on MongrelKV"*, or *"benchmarked against MongrelDB"*.
2. **Unmodified Official Releases:** Redistributing unmodified official releases, benchmark datasets, or adapter archives under their original names, while preserving all copyright, license, attribution, and trademark notices.
3. **Conformance Claims (*"MongrelKV-compatible"* / *"MongrelDB-compatible"*):** Describing an independent implementation or tool as compatible with MongrelKV or MongrelDB **if and only if** it passes the applicable official conformance test suite for the advertised format(s) and version(s).
4. **Technical Interoperability Identifiers:** Writing, reading, parsing, validating, or referencing binary wire magic headers (`"MKKV"`, `"MHSP"`, `"CHSP"` — hex `0x4D 0x4B 0x4B 0x56`, `0x4D 0x48 0x53 0x50`, `0x43 0x48 0x53 0x50`), `.sr`/WAL file formats, HTTP routes, manifest fields, and protocol/API identifiers strictly as required for technical interoperability. These identifiers serve a technical function, not branding.

## 3. Uses Requiring Prior Written Permission

You **must** obtain prior written permission from VisorCraft before:

1. **Modified Versions and Forks:** Distributing any modified version, fork, or derivative distribution under the **Mindfall**, **MongrelKV**, or **MongrelDB** name or logo. Forks and modified distributions — whether open-source or commercial — must adopt a distinct name and logo that cannot be confused with VisorCraft's marks.
2. **Products, Services, Companies, Domains, and Handles:** Incorporating `"Mindfall"`, `"MongrelKV"`, or `"MongrelDB"` (or any confusingly similar variation, abbreviation, or translation) into the name of a product, commercial service, company, organization, domain name, subdomain, package namespace, or social-media/registry account handle.
3. **Implied Endorsement or Official Status:** Using the marks or logos in a way that states or implies endorsement, sponsorship, partnership, certification, or official support by VisorCraft.
4. **Logo Modifications:** Altering, distorting, recoloring, cropping, or combining any official VisorCraft logo with other graphics or text.

## 4. Attribution Guidelines

- Use the **™** symbol (`Mindfall™`, `MongrelKV™`, `MongrelDB™`) on the first or most prominent mention in documentation, papers, websites, and announcements.
- Include the attribution notice where appropriate: *"Mindfall, MongrelKV, and MongrelDB are trademarks of VisorCraft."*
- Use each mark as a proper adjective followed by a generic noun when practical (e.g., *"the MongrelDB retrieval-contract paper"*, *"MongrelKV binary pages"*, *"the Mindfall P2 dense retriever"*), rather than as a verb or possessive.

## 5. Reservation of Rights & Contact

VisorCraft reserves all rights not expressly granted in this policy and may update this policy from time to time.

For trademark permission requests, branding questions, or reports of misuse, contact:

- **Email:** `legal@visorcraft.com`
- **Web:** `https://visorcraft.com`
