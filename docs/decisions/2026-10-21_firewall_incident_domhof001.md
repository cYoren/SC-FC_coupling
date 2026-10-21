# Firewall incident: confirmatory Domhof subject 001 present in exploration bundle

Logged (UTC): 2026-10-21T13:41:15Z
- The exploration data bundle (artifact scfc_exploration_data_s200.tar.gz) unintentionally contained Schaefer-200 files of Domhof
  subject 001, which is confirmatory. They were not listed in exploration_sha256.csv or provenance_downloads.jsonl. The most likely
  cause is a packaging error during HTTP-range zip extraction.
- Neither the exploration track nor the lead loaded them: scfc.io loaders raise FirewallError for confirmatory subjects, and no
  provenance entry exists. Both workspace copies were deleted unread (exploration track, then lead on 2026-10-21).
- Decision: subject 001 stays in the confirmatory set. The incident is disclosed in the frozen analysis plan and the manuscript.
