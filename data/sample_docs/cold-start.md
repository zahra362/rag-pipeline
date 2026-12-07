# The cold-start problem

Cold start happens when a recommender system must suggest items for a new
user, or suggest a new item to existing users, with almost no interaction
history. Collaborative filtering depends on past behaviour, so a new user
with no ratings gives the model very little to work with.

Common responses include asking a few onboarding questions, using item
content such as genre or description, recommending broadly liked items, and
exploring carefully so the system learns quickly. Each option trades off
immediate relevance against learning and fairness to new providers.

Cold start is also a fairness issue. New providers may never receive
exposure if the system only promotes items that already have many
interactions. Giving new items a measured chance to be seen helps the
catalogue stay open instead of freezing around early winners.
