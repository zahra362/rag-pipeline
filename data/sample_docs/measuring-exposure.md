# Measuring exposure over time

Exposure is how often, and how prominently, items are shown to users. A
single recommendation list is only a snapshot. Fairness questions usually
concern the distribution of exposure accumulated over many lists and many
days.

One simple measurement counts how much exposure each provider receives in a
time window and compares that share with a reference, such as the share of
relevant items the provider offers. Another approach looks at position:
items near the top of a list receive more attention than items lower down,
so equal counts do not always mean equal opportunity.

Measuring over time also reveals feedback loops. Items that receive exposure
collect more interactions, which can earn them even more exposure later.
Tracking the distribution over time helps designers notice when a small
initial advantage grows into a permanent gap.
