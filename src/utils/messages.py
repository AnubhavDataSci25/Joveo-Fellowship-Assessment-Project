"""Safe user-facing actions for graph errors."""

ERROR_ACTIONS = {
    "authentication": "Check the provider’s credentials, account access and model ID.",
    "rate_limit": "The provider quota was reached. Retry after its limit resets.",
    "run_budget": "The run reached its configured provider-call or active-time limit.",
    "transient": "The provider was temporarily unavailable. Retry the run later.",
    "invalid_output": "The provider returned invalid data. Try again with a clearer request.",
    "provider": "Check the provider’s service status and configured model.",
}
