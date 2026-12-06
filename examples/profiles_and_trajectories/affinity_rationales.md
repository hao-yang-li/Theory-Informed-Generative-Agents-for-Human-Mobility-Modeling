# Neighborhood affinity rationales

These three model responses explain the income- and race-based neighborhood affinity weights for the [selected synthetic profiles](profiles_27.json). The comments and values are reproduced from the model outputs.

## T02 · NYC_0280

```python
# Preferences for an Information-sector worker (female, 18-60) living in a
# high-income, high-education neighborhood.
#
# Income: My daily routines (work, errands, dining) tend to run through
# commercial districts in higher-income areas near tech and office hubs, so
# those destinations are somewhat more familiar and convenient for me.
# Medium-income areas are nearly as likely. They often hold good local
# restaurants, shops, and cultural spots. Low-income areas get a mild
# reduction, which reflects less overlap with my usual routes and
# familiarity, not any avoidance. Distance and place type already capture
# most of my choices, so these effects stay modest.
#
# Race: The racial composition of a neighborhood shouldn't change whether I
# visit a given cafe, store, or clinic. What matters is the place itself
# and how far it is. I keep these values at or near neutral. A very slight
# familiarity effect for areas resembling my home neighborhood is the most
# that is realistic.
cbg_preferences = {
    'income': {'High': 1.15, 'Medium': 1.05, 'Low': 0.9},
    'race': {'White': 1.03, 'Black': 1.0, 'Other': 1.0}
}
```

## T23 · NYC_0020

```python
# Preferences for a Black woman, aged 18-60, working in construction, living in a
# low-income neighborhood whose residents have relatively high education levels.
# Each value multiplies how likely I am to pick a destination compared with an
# otherwise identical one (same distance, same type of place).

cbg_preferences = {
    'income': {
        # Construction work often takes me to developing or higher-income areas
        # for jobs and supplies, and those areas can offer good amenities.
        # Higher prices hold me back a little, so the boost is modest.
        'High': 1.05,
        # Medium-income areas balance affordability, amenities and comfort.
        # This is my most preferred level.
        'Medium': 1.15,
        # Low-income areas match my home context. They are familiar and
        # affordable, so I am comfortable going there for everyday errands.
        'Low': 1.1,
    },
    'race': {
        # Racial composition matters less to me than distance and the type of
        # place, so all values stay close to 1.0.
        # A slight discount reflects occasional concerns about feeling
        # unwelcome in some predominantly White areas.
        'White': 0.95,
        # Mostly Black neighborhoods offer familiarity, community ties and
        # social networks, which gives a mild preference.
        'Black': 1.15,
        # Diverse or mixed neighborhoods tend to feel inclusive and welcoming.
        'Other': 1.05,
    }
}
```

## T18 · NYC_0534

```python
# Profile: Female, over 60, race "Other", works in other services (personal care, repair, etc.),
# lives in a medium-income, highly educated neighborhood.
#
# Income logic:
# - Medium-income areas feel most familiar and comfortable. They match my home
#   neighborhood and usually have affordable everyday services.
# - High-income areas are slightly attractive for well-kept, quieter spaces and quality
#   amenities, but prices can be higher, so the boost is modest.
# - Low-income areas get a small reduction. As an older adult on a moderate budget I lean
#   toward familiar places, and I may worry more about walkability and upkeep. The effect
#   is kept mild because cost and service needs still matter.
#
# Race logic:
# - As someone of "Other" race, I may feel slightly more at ease in places with a similar
#   community, where culturally familiar shops, food and social networks are more common.
# - Otherwise the racial makeup of a neighborhood makes little difference to my choices,
#   so White and Black areas stay near neutral.
cbg_preferences = {
    'income': {'High': 1.05, 'Medium': 1.15, 'Low': 0.9},
    'race': {'White': 1.0, 'Black': 0.97, 'Other': 1.1}
}
```
