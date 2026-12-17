import pandas as pd
import great_expectations as gx

# the 30 feature columns we expect (in order)
EXPECTED_COLUMNS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

# set up the GE context once (in-memory, ephemeral)
context = gx.get_context()

# define a data source + asset for pandas DataFrames
data_source = context.data_sources.add_pandas("transactions_source")
data_asset = data_source.add_dataframe_asset(name="transaction_asset")

# define a batch definition (how we feed data in)
batch_definition = data_asset.add_batch_definition_whole_dataframe("transaction_batch")

# build the expectation suite (the validation rules)
suite = context.suites.add(gx.ExpectationSuite(name="transaction_suite"))

# rule 1: Amount should not be null
suite.add_expectation(
    gx.expectations.ExpectColumnValuesToNotBeNull(column="Amount")
)

# rule 2: Amount should be >= 0 (no negative transactions)
suite.add_expectation(
    gx.expectations.ExpectColumnValuesToBeBetween(column="Amount", min_value=0)
)


def validate_transaction(transaction: dict) -> bool:
    """Returns True if the transaction passes all expectations, else False."""
    # turn the single transaction into a 1-row DataFrame
    df = pd.DataFrame([transaction])

    # check: does it have all 30 expected columns?
    if list(df.columns) != EXPECTED_COLUMNS:
        return False

    # run GE validation
    batch = batch_definition.get_batch(batch_parameters={"dataframe": df})
    results = batch.validate(suite)

    return results.success


# quick test
if __name__ == "__main__":
    # a valid transaction (30 features)
    good = {col: 0.0 for col in EXPECTED_COLUMNS}
    good["Amount"] = 100.0
    print("Valid transaction passes?", validate_transaction(good))

    # a bad transaction (negative amount)
    bad = {col: 0.0 for col in EXPECTED_COLUMNS}
    bad["Amount"] = -50.0
    print("Bad transaction (negative amount) passes?", validate_transaction(bad))