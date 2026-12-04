Feature: 3-Class DenseNet-201 Lettuce Disease Diagnostics

  Scenario: Black Leaf Spot detection
    Given a set of DenseNet-201 probabilities for Black Leaf Spot 0.85, Healthy 0.10, and Leaf Miner 0.05
    When the system evaluates the 3-class diagnostic output
    Then the primary classification should be "Black_Leaf_Spot" at 85.0%