# Data and Codepoint Audit

## Codepoint audit (Ethiopic block U+1200-U+137F)

- Total codepoints in range: 384
- Assigned ETHIOPIC SYLLABLE characters (factorizable): 326
- Non-syllabic pass-through characters (punctuation/numerals/marks): 35
- Remaining unassigned/other codepoints: 23

- Row width distribution (num rows with N assigned syllables):
  - width 3: 1 rows
  - width 5: 6 rows
  - width 7: 3 rows
  - width 8: 34 rows

- Irregular (non-8-wide) rows: 10
  - 0x1248: assigned offsets [0, 2, 3, 4, 5] (missing [1, 6, 7])
  - 0x1250: assigned offsets [0, 1, 2, 3, 4, 5, 6] (missing [7])
  - 0x1258: assigned offsets [0, 2, 3, 4, 5] (missing [1, 6, 7])
  - 0x1288: assigned offsets [0, 2, 3, 4, 5] (missing [1, 6, 7])
  - 0x12B0: assigned offsets [0, 2, 3, 4, 5] (missing [1, 6, 7])
  - 0x12B8: assigned offsets [0, 1, 2, 3, 4, 5, 6] (missing [7])
  - 0x12C0: assigned offsets [0, 2, 3, 4, 5] (missing [1, 6, 7])
  - 0x12D0: assigned offsets [0, 1, 2, 3, 4, 5, 6] (missing [7])
  - 0x1310: assigned offsets [0, 2, 3, 4, 5] (missing [1, 6, 7])
  - 0x1358: assigned offsets [0, 1, 2] (missing [3, 4, 5, 6, 7])

**Conclusion:** the naive `(codepoint - 0x1200) % 8` scheme is INCORRECT for 10 irregular rows (labialized sub-series) and for all 35 non-syllabic codepoints (punctuation, wordspace, numerals, combining marks). The fixed `EthiopicTokenizer` in src/ethiopic_tokenizer.py uses an audit-derived per-row table instead, refuses to fabricate unassigned codepoints during defactorization, and passes non-syllabic codepoints through unchanged. See that module's docstring for full detail.


## Corpus profiling

### train
- Path: `/home/claude/ethiopic-tokenization/data/amharic.train.clean.text`
- Lines: 1500
- Words (whitespace-split): 10321
- Characters: 60449
- Ethiopic-block character fraction: 0.8541
- Encoding: confirmed UTF-8 (strict decode succeeded)

### dev
- Path: `/home/claude/ethiopic-tokenization/data/amharic.dev.clean.text`
- Lines: 100
- Words (whitespace-split): 744
- Characters: 4402
- Ethiopic-block character fraction: 0.8537
- Encoding: confirmed UTF-8 (strict decode succeeded)

### test
- Path: `/home/claude/ethiopic-tokenization/data/amharic.test.clean.text`
- Lines: 100
- Words (whitespace-split): 690
- Characters: 3942
- Ethiopic-block character fraction: 0.8503
- Encoding: confirmed UTF-8 (strict decode succeeded)

### Sample of 20 random train lines
- ቸሰሰሀ ረሸፐነዐቸ ፐነረሰሰሐ ፐረ ወደወፀ አፐረፀተ
- ቀሐፀ ጸለ ሸሰሰመመቸ ወደቀበ ዐመሀሐለሐ ለፀቀመፈዐደ ሠመጸሸወፀ ኘሀኘጸሐደሐነ ወተዐገተዘ
- ዘበዐጸገነሠነ ሐጰዘሰ ጠወሐነበ ደጸ ዐፀተጠሸሰ ወጸዘ
- ነመዐሐጸ በፀፐጠሠ ሸፈሀሀፀቀፀሐ ለተፀረከሐ ፈለዐሐዐበጠጸ ጰለሰሐጠሠ ፀደሐ
- ደተመጰአአቸፈ በጠፈ ፀጸገሰጠቀዘመ ረሀገነ
- አለቀረ ፈሐነለ ሠተሐፈዐ ጠከ ፈወረጠከቀሸ
- ገቸሀሸ ሸጰደበሠሸወቸ ተሀኘነረረበ ሠአለለቀገ
- አጠ ኘበ ረፀሐጸሸሐጠጰ ጠለገለ ቸከ ተቀ በዐመለከደሀ ጰሀለቀ ወዐ
- ሀሐሰሠጰቀዘፀ ሰቸፀረ ሰረፀቸ ነገዘሸከ ኘገነ ተጰፐጸጠ መተሀለሸ ተደከዘ ሐዘበሰሰለ
- ቸደተኘ ጰወዘነረ ኘሰ መፐረሀሠሰ ረሀበቸጠቸጰ ሰኘ ሰኘጰደሀወጸ አቀቀፈረለ ወሰቀረ
- ፐሠነለለአገ ረፈዐለፐ ለረረመጸ ወሰጰቸቀ ለሰሠተፀሰፈጠ ቸለ
- ጰፀበ ፐተጠፈዐ ኘፈጠጰሀገፐ ጸኘተ አፈዐነጸጰጸ
- ቸመመሀመ ገገመነጠጠ ሀጰሠሀቀወረገ ፀሰለደሐፀነሠ ወጰሐዐ
- ዐዐቀጠ ፀነለሠሸ ጰጠዘ ሸጰ ለዘቸጸቸገዘ ዐረጠፈገ ሰለገጸሀጠ ኘበጸደሠ ሸቀጠረኘሐበዐ ነሰ
- ረቀሸሐቀሰ መጠከጰ ፐኘመ ቀወነከደጰረቀ ጰሐሀጸከከ ዐሰሰከጰፀ ወነበ ደሐሀሀፈ ሀረገደ
- ፐለፈደሐነነለ ረከደፈ ወሠፐነኘተዐዘ በነጸፈሸ ሠረገጠደለመሀ ሐወከአ
- ሠቸሐጠሀ ጸወወሐወለረ ገፐአከለሀዐ መዘረለ ከረከ በፀከአሐነ ደተኘዐ ጠጠቀኘሸነ
- ወሀነጰ ሸፐጸፐወ ጰደ ለመኘ ኘጸወ ረዘአቀ
- ወከ ዘቀፀገዘዘዘ ሠበረከ ደሸሸረለሠዘፈ
- ጰአዘ ሸፐፐ ተመ ዐከጸሠ ፀኘመ ቸኘተዐጠገቀ ረጸ ኘፀተወገመአዘ

### Roundtrip losslessness on 1500 random train lines
- Pass rate: 1.000000