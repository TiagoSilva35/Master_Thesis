Feature: CausalArena's scoring protocol
  How our benchmark scores and names runs, so that our numbers can sit next to the
  public leaderboard's. Every scenario is built by hand: no files are downloaded.

  Scenario: A run that failed is scored as an empty graph, in the report and in the export
    Given the true arrows a → b, b → c and c → d over the variables a, b, c and d
    And a kairos run on that graph that failed with "ValueError: boom"
    When the run is scored
    Then its F1, precision and recall are 0
    And its SHD is 3, the number of true arrows
    And its exported row has status "failed", F1 0, SHD 3 and the error in its note

  Scenario: nSHD is SHD divided by d (d − 1)
    Given the true arrows a → b and b → c, and the found arrows b → a and a → c
    When the found arrows are compared with the true ones
    Then the SHD is 3: one turned arrow, one extra and one missing
    And over 3 variables the nSHD is 3 / 6 = 0.5

  Scenario Outline: Without a measurement scale, a variable's kind comes from its number of distinct values
    Given a variable with <levels> distinct values and the measurement scale "<scale>"
    When kairos reads it with standardised=<standardised>
    Then kairos treats that variable as <kind>

    Examples:
      | levels | scale      | standardised | kind       |
      | 2      |            | False        | binary     |
      | 5      |            | False        | ordinal    |
      | 10     |            | False        | ordinal    |
      | 11     |            | False        | continuous |
      | 2      | continuous | True         | binary     |
      | 7      | nominal    | True         | ordinal    |
      | 50     | binary     | True         | continuous |

  Scenario Outline: A scenario's graph_key is its file name up to the first "__"
    Given a scenario whose first file is "<path>"
    Then its graph_key is "<key>"

    Examples:
      | path                                                                                                   | key                                     |
      | scm/semantic/data/semantic_obs_int/semantic_finance_and_credit_toy_loans__semantic_obs_int__rep000.npz | semantic_finance_and_credit_toy_loans   |
      | scm/synthetic/data/obs_only/chain_d010_scm00__obs_only__rep000.npz                                     | chain_d010_scm00                        |
