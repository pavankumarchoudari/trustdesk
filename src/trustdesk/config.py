"""Business numbers in one place.

The policy document (data/policy.md) states these same numbers, and a test
checks that the two never drift apart.
"""

RETURN_WINDOW_DAYS = 30          # refunds allowed up to 30 days after delivery
AUTO_REFUND_LIMIT = 2000         # refunds up to this amount (₹) are approved automatically
CANCELLABLE_STATUSES = ("placed", "packed")   # once shipped, an order can't be cancelled
ORDER_STATUSES = ("placed", "packed", "shipped", "delivered", "cancelled")
