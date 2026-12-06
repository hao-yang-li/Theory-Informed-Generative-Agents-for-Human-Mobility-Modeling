# Regular-week rationales for the 27 profiles

For each [synthetic profile](profiles_27.json), the three archived model responses below explain its POI-category preferences, neighborhood affinity weights, and exploration probabilities. The responses describe profile-level parameters shared by agents of that type. The [50-visit trajectories](trajectories_27.csv) use the same T01–T27 labels. The regular-week simulations used a fixed distance exponent of 2.

- High home-CBG income: [T01](#t01) · [T02](#t02) · [T03](#t03) · [T04](#t04) · [T05](#t05) · [T06](#t06) · [T07](#t07) · [T08](#t08) · [T09](#t09)
- Medium home-CBG income: [T10](#t10) · [T11](#t11) · [T12](#t12) · [T13](#t13) · [T14](#t14) · [T15](#t15) · [T16](#t16) · [T17](#t17) · [T18](#t18)
- Low home-CBG income: [T19](#t19) · [T20](#t20) · [T21](#t21) · [T22](#t22) · [T23](#t23) · [T24](#t24) · [T25](#t25) · [T26](#t26) · [T27](#t27)

## T01

`NYC_0944` · High home-CBG income · White · Under 18 years

### POI-category preferences

```python
# Profile: Female teenager (under 18), White, living in a high-income, high-education neighborhood.
# Works part-time in arts/entertainment/recreation and accommodation/food services
# (e.g., a cafe, movie theater, or recreation center job).

scores = [
    0.55,  # 0: Retail/Transportation - shopping at malls and stores with friends is common for teens;
           #    I also rely on transit and rides to get around since I'm too young to drive much.
    0.35,  # 1: Others - occasional errands, religious or community activities, and personal services.
    0.90,  # 2: Educational Services - school is my primary daily destination as a minor;
           #    a high-education neighborhood also means extracurriculars and tutoring.
    0.20,  # 3: Health Care - mostly routine checkups and the dentist, so I visit rarely.
    0.75,  # 4: Arts/Entertainment/Recreation - I'm drawn to this through my job sector,
           #    plus sports, parks, movies, and hobbies typical of teens in affluent areas.
    0.70,  # 5: Accommodation/Food Services - part-time work at food venues, plus hanging out
           #    at cafes and fast-food spots with friends.
]
```

### Neighborhood affinity

```python
# Profile: a teenage girl from a high-income, highly educated neighborhood,
# working part-time in arts/entertainment or food service.
#
# Income: As a minor without a car, I mostly go where my parents drive me,
# where my school and activities are, and where my part-time job is. These
# places tend to sit in or near high-income areas like my own, so familiarity
# and parental comfort give a modest lift to high-income destinations.
# My job and my social life also take me to malls, cafes, venues, and
# entertainment districts, many of which are in middle-income areas, so
# Medium stays near neutral. Low-income areas are slightly less likely only
# because they are less familiar and less on my usual routes, not because
# I avoid them.
#
# Race: The racial makeup of a neighborhood should not drive where I go.
# What matters is the activity, the distance, and who I'm going with.
# All race values are therefore neutral at 1.0.
cbg_preferences = {
    'income': {'High': 1.15, 'Medium': 1.0, 'Low': 0.9},
    'race': {'White': 1.0, 'Black': 1.0, 'Other': 1.0}
}
```

### Exploration and return

```python
# Exploration probabilities based on visited count (S)
# S=1-4, S=5-9, S=10-14, S=15-19, S=20-24, S>=25
# As a teenage girl (under 18), much of my week is anchored to a few core places:
# home, school, and my part-time job in food service/recreation (e.g., a cafe or rec center).
# So early in the week I return to these places often, which keeps early exploration
# moderate rather than near 1.0.
# Living in a high-income, high-education neighborhood gives me access to after-school
# activities, shops, and eateries, and some curiosity about new hangouts with friends.
# That keeps a noticeable share of trips going to new places even later in the week.
# Without a driver's license, though, I have a limited range, so exploration tapers
# down gradually as my set of visited places grows.
exploration_probs = [0.62, 0.45, 0.34, 0.26, 0.21, 0.17]

# Being under 18, I mostly depend on parents, walking, biking, or transit to get around.
# Far-away places are harder to reach, so distance discourages me more than it does
# a typical adult resident. My activities (school, work shifts, friends) also cluster
# near home.
alpha_multiplier = 1.4
```

## T02

`NYC_0280` · High home-CBG income · White · 18 to 60 years

### POI-category preferences

```python
# Profile: White female, 18-60, working in the Information sector (tech/media),
# living in a high-income, highly educated neighborhood.

scores = [
    0.6,   # 0: Retail/Transportation - shopping is a routine need, and commuting/transit hubs
           #    are used regularly. Higher income supports discretionary retail trips.
    0.7,   # 1: Others - covers offices and professional/personal services. As an Information
           #    sector worker, many weekday trips go to office/coworking spaces and services.
           #    Not inflated just because it is abundant nearby.
    0.3,   # 2: Educational Services - a highly educated background brings some interest in
           #    workshops, libraries, or courses, or dropping off kids. Still not a daily need.
    0.35,  # 3: Health Care - moderate. Regular checkups, wellness, and possibly family care.
           #    Higher-income residents use preventive care more.
    0.65,  # 4: Arts/Entertainment/Recreation - working-age professionals with high income often
           #    go to gyms, fitness studios, museums, theaters, and events.
    0.8    # 5: Food Services - frequent coffee runs, lunches near work, and dining out socially.
           #    This fits an urban, higher-income, information-sector lifestyle.
]
```

### Neighborhood affinity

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

### Exploration and return

```python
# Exploration probabilities based on visited count (S)
# S=1-4, S=5-9, S=10-14, S=15-19, S=20-24, S>=25
# As a working-age woman in the Information sector living in a high-income,
# high-education neighborhood, I have a fairly varied lifestyle: cafes, restaurants,
# shops, gyms and occasional cultural outings. Early in the week I still bounce
# between core anchors (home-area grocery, office, gym), so early exploration
# is high but not near 1.0. As my weekly set of places grows, I settle into
# routines and return more often. I still try new venues regularly
# (new restaurants, after-work spots), so exploration declines gradually rather
# than collapsing.
exploration_probs = [0.62, 0.50, 0.40, 0.33, 0.28, 0.24]

# Information-sector jobs often allow some flexibility (hybrid/remote days),
# and a high-income household likely has a car or easy transit access, so
# travel cost matters less to me. I'm willing to travel somewhat farther
# for a place I like, though time constraints from work keep me from
# ignoring distance entirely.
alpha_multiplier = 0.85
```

## T03

`NYC_1690` · High home-CBG income · White · Over 60 years

### POI-category preferences

```python
# Profile: Male, over 60, white, working in manufacturing, living in a high-income,
# high-education neighborhood. The scores reflect intrinsic interests, not just what is nearby.

scores = [
    0.6,   # 0: Retail/Trade/Transportation/Warehousing - manufacturing work ties to supply chains
           #    and warehousing; also regular errands like groceries and hardware stores.
    0.5,   # 1: Others - general services (banks, repair, religious or civic places) used
           #    moderately, regardless of how abundant they are nearby.
    0.1,   # 2: Educational Services - over 60 with no school-age dependents, so rarely visited.
    0.7,   # 3: Health Care & Social Assistance - older age means frequent doctor visits,
           #    checkups and pharmacies; a high-income area supports good access to care.
    0.5,   # 4: Arts, Entertainment & Recreation - some leisure (golf, parks, clubs) with more
           #    free time near retirement, but moderate rather than very active.
    0.55,  # 5: Accommodation & Food Services - a higher-income household dines out fairly
           #    often, such as diners, coffee with friends and family meals.
]
```

### Neighborhood affinity

```python
# Profile: retired-age (60+) white male, manufacturing background, living in a
# high-income, high-education neighborhood.
#
# INCOME:
# - My routine trips (groceries, hardware, pharmacy, doctor visits) mostly happen
#   in and around my own affluent area, so high-income areas get a modest boost
#   from familiarity and proximity of habit.
# - Coming from manufacturing, I'm comfortable in working- and middle-class areas.
#   Supply houses, auto parts stores, diners and old-friend hangouts are often
#   there, so medium-income areas are close to neutral.
# - Low-income areas are slightly below neutral. This reflects habit and less
#   familiarity, not avoidance. A good shop or a friend's place there still
#   draws me.
#
# RACE:
# - A neighborhood's racial composition has no bearing on where I choose to go.
#   What matters is the place itself: its type, quality, convenience and distance.
#   All categories are set to neutral (1.0).
cbg_preferences = {
    'income': {'High': 1.15, 'Medium': 1.05, 'Low': 0.9},
    'race': {'White': 1.0, 'Black': 1.0, 'Other': 1.0}
}
```

### Exploration and return

```python
# Exploration probabilities based on visited count (S)
# S=1-4, S=5-9, S=10-14, S=15-19, S=20-24, S>=25
# As a man over 60 in manufacturing, possibly near or in retirement, my week revolves
# around a few anchors: home-area grocery, workplace, pharmacy or clinic, a regular diner.
# Early on I still add new venues (errands, appointments), but I return to my core spots often.
# My routines are fairly settled, so exploration declines steadily.
# A high-income neighborhood still gives me the means for occasional new restaurants or
# outings, so I keep a modest share of new places even late in the week.
exploration_probs = [0.55, 0.42, 0.32, 0.25, 0.20, 0.16]

# Older age makes me a bit more distance-sensitive. I prefer familiar, nearby places and
# less driving or travel hassle. Owning a car in an affluent area softens this somewhat.
alpha_multiplier = 1.2
```

## T04

`NYC_1785` · High home-CBG income · Black · Under 18 years

### POI-category preferences

```python
# Profile: Male, under 18, from a high-income, medium-education neighborhood.
# Job sector is listed as Educational services / health care, but at this age
# the main daily anchor is school, not a workplace.

scores = [
    0.5,   # 0: Retail/Transportation - shopping trips with family, malls, using transit to get around
    0.3,   # 1: Others - occasional miscellaneous errands, low intrinsic interest
    0.9,   # 2: Educational Services - school is the core daily destination; also tutoring and after-school programs
    0.25,  # 3: Health Care & Social Assistance - occasional checkups or youth programs; part-time work in this sector is possible but limited
    0.8,   # 4: Arts/Entertainment/Recreation - sports, parks, gyms, movies, hanging out with friends
    0.65,  # 5: Accommodation & Food - fast food and cafes with friends; a high-income area supports spending on eating out
]
```

### Neighborhood affinity

```python
# Profile: Black male under 18, living in a high-income, medium-education neighborhood.
# As a minor, my trips mostly depend on school, family errands, and parents' routines,
# so neighborhood traits shift my choices only modestly.

cbg_preferences = {
    'income': {
        # Familiar territory. My home area is high-income, and my school, activities,
        # and family errands likely cluster in similar neighborhoods.
        'High': 1.15,
        # Medium-income areas often have affordable food spots, parks, and youth
        # activities that fit a teen's budget. Comfortable and accessible.
        'Medium': 1.1,
        # Slightly less likely, mainly because these areas are farther from my usual
        # routines and parents may limit where a minor goes on his own.
        'Low': 0.9
    },
    'race': {
        # Racial composition matters little for where a teen goes, which is mostly
        # set by school, family, and activities. Values stay close to neutral.
        # The small tilt toward 'Black' reflects visiting relatives, friends,
        # churches, and community spaces where I feel a sense of belonging.
        'White': 1.0,
        'Black': 1.1,
        'Other': 1.0
    }
}
```

### Exploration and return

```python
# Exploration probabilities based on visited count (S)
# S=1-4, S=5-9, S=10-14, S=15-19, S=20-24, S>=25
# As a male teen (under 18), my week is anchored by school, home and a few hangouts
# (a nearby store, a fast-food spot, a park or rec center). Early in the week I
# return to school and these core spots repeatedly, so even when S is small I
# don't always explore. I'm curious and social, though: friends pull me to new
# venues (a different shop, an arcade, a game, a new food place), so exploration
# declines gradually and stays noticeable late in the week. My routine is fairly
# structured around school, so overall exploration is moderate.
exploration_probs = [0.60, 0.46, 0.36, 0.29, 0.24, 0.20]

# I'm too young to drive and rely on walking, biking, rides from family, or
# transit. That makes distance a bigger barrier than for a typical adult resident.
# My high-income neighborhood may give me some access to rides from family, which
# softens this a little, but I still mostly stay close to home and school.
alpha_multiplier = 1.3
```

## T05

`NYC_0109` · High home-CBG income · Black · 18 to 60 years

### POI-category preferences

```python
# Profile: Black female, aged 18-60, working in wholesale trade, living in a
# high-income, high-education neighborhood. Scores reflect intrinsic interests,
# not simply what is abundant nearby.

scores = [
    0.85,  # 0: Wholesale & Retail Trade, Transportation and Warehousing
           # My job is in wholesale trade, so I visit these places often
           # (commuting, warehouses, distribution sites). With a high
           # household income, I also shop at retail stores regularly.
    0.50,  # 1: Others
           # Everyday errands like banks, personal services, salons and
           # religious or community organizations. Moderate, steady interest.
    0.30,  # 2: Educational Services
           # As a working adult I am not a full-time student. My well-educated
           # neighborhood suggests some interest in continuing education,
           # libraries, or school-related trips for family.
    0.45,  # 3: Health Care and Social Assistance
           # Regular checkups, women's health care, and wellness visits.
           # Higher income supports proactive health care use, so a
           # moderate score.
    0.55,  # 4: Arts, Entertainment, and Recreation
           # Gyms, parks, cultural events, and entertainment on weekends.
           # This fits a working-age adult with disposable income.
    0.75,  # 5: Accommodation and Food Services
           # Frequent dining out, coffee runs, and work lunches. My job
           # involves business meetings, and higher income makes
           # restaurants a common destination.
]
```

### Neighborhood affinity

```python
# Based on my profile: a Black woman, working age, employed in wholesale trade,
# living in a high-income, highly educated neighborhood.
#
# Income logic:
# - I live in a high-income area, so higher-income destinations are familiar and
#   convenient for my daily routines (shopping, dining, services). This gives a mild boost.
# - Medium-income areas are where many everyday errands and work-related trips
#   (warehouses, suppliers, retail hubs) take place, so they are close to neutral.
# - Low-income areas are not something I avoid. My wholesale trade job may take me to
#   industrial or logistics districts, which often sit in lower-income CBGs.
#   So the reduction is only slight.
#
# Race logic:
# - These scores reflect a modest familiarity effect, not a strong preference.
#   I may feel slightly more at home in places with Black community presence
#   (churches, social venues, family and friends), giving a small boost.
# - White-majority and mixed or other areas are part of my daily life, since my
#   high-income neighborhood and workplace are likely diverse or majority White.
#   Both are kept near neutral.
cbg_preferences = {
    'income': {'High': 1.15, 'Medium': 1.0, 'Low': 0.9},
    'race': {'White': 1.0, 'Black': 1.1, 'Other': 1.0}
}
```

### Exploration and return

```python
# Exploration probabilities based on visited count (S)
# S=1-4, S=5-9, S=10-14, S=15-19, S=20-24, S>=25
# I'm a working-age woman in wholesale trade. Early in the week my trips are anchored
# to a few core venues (workplace, home-area grocery store, gym), so not every early
# trip is new. Still, with only a handful of places visited, most next trips go to new venues.
# My job may involve visits to suppliers, client sites and warehouses, and my
# high-income, high-education neighborhood gives me the means to try new restaurants,
# shops and leisure spots. So exploration stays fairly high but declines gradually
# as my weekly set of places grows. Even late in a ~50-visit week, a noticeable
# share of trips still goes to new places (errands, dining, appointments).
exploration_probs = [0.62, 0.50, 0.41, 0.34, 0.29, 0.25]

# A high-income neighborhood suggests car access and flexible travel, and wholesale
# work often involves trips across the metro area to distribution and client sites.
# Distance therefore deters me a bit less than it does a typical resident. However,
# balancing work and daily errands keeps me from being fully indifferent to distance.
alpha_multiplier = 0.85
```

## T06

`NYC_1475` · High home-CBG income · Black · Over 60 years

### POI-category preferences

```python
# Profile: Male, over 60, working in professional/scientific/management services,
# living in a high-income, highly educated neighborhood.

scores = [
    0.55,  # 0: Retail/Transportation - regular errands, groceries, and transit use;
           #    moderate interest, as shopping is practical rather than recreational at this age.
    0.60,  # 1: Others - professional/office services, religious and civic organizations,
           #    personal services; tied to work in management/professional services and community life.
    0.25,  # 2: Educational Services - children are likely grown, so low direct need;
           #    some interest from an educated background (lectures, continuing education).
    0.75,  # 3: Health Care - over 60, so routine checkups and medical appointments
           #    become a frequent and important reason for trips.
    0.45,  # 4: Arts/Entertainment/Recreation - high-income, educated residents may enjoy
           #    museums, theaters, golf, or parks, but at a moderate pace.
    0.55,  # 5: Accommodation & Food - dining out with family, friends, or colleagues
           #    is common with higher disposable income.
]
```

### Neighborhood affinity

```python
# Preferences for an older Black male professional (scientific/management services)
# living in a high-income, high-education neighborhood.
# These are moderate multipliers that reflect familiarity and routine, not strong
# avoidance. Distance and type of place still dominate where I actually go.

cbg_preferences = {
    'income': {
        # My daily routines, colleagues and social circle are mostly in
        # higher-income areas, so destinations there feel most familiar.
        'High': 1.2,
        # Middle-income areas are also part of my regular errands and visits.
        'Medium': 1.05,
        # I still go to lower-income areas for family, church or specific
        # shops, just a bit less often given where my routines are anchored.
        'Low': 0.85,
    },
    'race': {
        # Professional and neighborhood life brings me into mostly-White areas
        # regularly, so they make little difference to my choices.
        'White': 1.0,
        # A modest preference for predominantly Black neighborhoods, which
        # reflects community ties, churches, social networks and cultural
        # familiarity that matter more to me at this stage of life.
        'Black': 1.2,
        # Diverse or other-majority areas are neutral to slightly positive,
        # with no strong pull either way.
        'Other': 1.0,
    }
}
```

### Exploration and return

```python
# Exploration probabilities based on visited count (S)
# S=1-4, S=5-9, S=10-14, S=15-19, S=20-24, S>=25
# I'm a man over 60 working in professional/management services and living in a well-off,
# well-educated neighborhood. My week is anchored by a few core places: the office (or a
# client site), a nearby grocery store, a pharmacy or clinic, and maybe a favorite cafe.
# Early in the week I still add new venues fairly often, since errands, appointments and
# meetings spread across different places, but I also return to those core spots repeatedly.
# As my set of places grows, I settle into routine. Older adults tend to have steadier
# habits, so my exploration declines a bit more than average. Higher income and a
# professional network still keep some novelty going (restaurants, events, social visits),
# so the decline stays gradual rather than dropping to zero.
exploration_probs = [0.62, 0.45, 0.34, 0.26, 0.21, 0.17]

# Distance sensitivity: at over 60, long trips are more tiring and less appealing, so
# distance discourages me somewhat more than it does a typical resident. On the other hand,
# a high-income household likely means reliable access to a car, and professional
# commitments sometimes take me farther. Together these give a modest increase above 1.0.
alpha_multiplier = 1.2
```

## T07

`NYC_0891` · High home-CBG income · Other · Under 18 years

### POI-category preferences

```python
# Profile: Female, under 18, living in a high-income, high-education neighborhood.
# The job sector entry (professional/scientific/management services) most likely reflects
# a part-time job, an internship, or a household context. My daily life centers on school.

scores = [
    0.55,  # 0: Retail/Transportation - shopping malls, stores, and transit stops are common
           #    teen destinations, and with high household income I shop fairly often.
    0.40,  # 1: Others - miscellaneous services, plus occasional visits tied to the
           #    professional-services job sector. Not a primary driver for a minor.
    0.95,  # 2: Educational Services - school is my main daily destination. In a
           #    high-education neighborhood I likely also attend tutoring and enrichment classes.
    0.25,  # 3: Health Care - occasional doctor or dentist visits only. Young people
           #    rarely need frequent care.
    0.70,  # 4: Arts/Entertainment/Recreation - sports, parks, movies, museums, and
           #    extracurricular activities, which high-income families often support.
    0.65,  # 5: Food Services - cafes, fast food, and hanging out with friends after school
           #    are popular social activities for teens.
]
```

### Neighborhood affinity

```python
# Profile: a female teenager (under 18) living in a high-income, highly educated neighborhood.
# The job sector listed is professional/scientific services, but at my age my daily trips
# are mostly to school, after-school activities, shopping and food with friends or family.
# Most of my destinations are chosen for distance, convenience and parental comfort,
# so neighborhood characteristics play only a modest role.

cbg_preferences = {
    'income': {
        # My routines (school, activities, family errands) mostly happen in areas like
        # my own, and parents tend to steer teens toward familiar places, so there is
        # a mild tilt toward high-income areas.
        'High': 1.2,
        # Medium-income areas are common for malls, food spots and recreation that
        # teens use, so they are roughly neutral.
        'Medium': 1.0,
        # Slightly lower, mainly because these areas are less familiar and are less
        # often part of my and my family's usual travel patterns, not because of any
        # dislike of them.
        'Low': 0.85,
    },
    'race': {
        # Racial composition matters little in choosing where to go. Places are picked
        # for what they offer and how close they are. Values stay near neutral, with
        # only a very slight familiarity effect toward neighborhoods resembling my own
        # community.
        'White': 1.0,
        'Black': 1.0,
        'Other': 1.05,
    }
}
```

### Exploration and return

```python
# Exploration probabilities based on visited count (S)
# S=1-4, S=5-9, S=10-14, S=15-19, S=20-24, S>=25
# As a teenager under 18, my week revolves around a few core anchors: home, school,
# and maybe a part-time/after-school spot. Early in the week I keep bouncing between
# these, so even at small S I don't always explore. Living in a high-income, highly
# educated neighborhood gives me access to extracurriculars (lessons, clubs, tutoring),
# cafes and shops with friends, so I still try a fair number of new venues. As my set
# of places grows, I mostly cycle back to school and familiar hangouts, but a
# noticeable share of trips still goes to new spots (new food places, events, stores).
exploration_probs = [0.60, 0.45, 0.36, 0.30, 0.25, 0.21]

# I can't drive yet, so I depend on walking, transit, or parents for rides. That makes
# distant destinations noticeably less attractive than for a typical adult resident.
# Parental rides in a well-off area soften this a bit, so it's moderately above 1.0.
alpha_multiplier = 1.3
```

## T08

`NYC_0193` · High home-CBG income · Other · 18 to 60 years

### POI-category preferences

```python
# Profile: Working-age female (18-60) in professional, scientific, management,
# and administrative services, living in a high-income neighborhood.
# Scores reflect intrinsic interests, not just what is abundant nearby.

scores = [
    0.65,  # 0: Retail/Transport - regular shopping for groceries and household goods,
           #    plus commuting through transit hubs for an office-based job.
    0.60,  # 1: Others - professional services, offices, banks, and personal errands
           #    that come with a white-collar job and an adult lifestyle.
    0.25,  # 2: Educational Services - occasional workshops or professional development,
           #    possibly dropping off kids, but not a daily destination.
    0.40,  # 3: Health Care - moderate routine visits (checkups, dental, wellness),
           #    somewhat higher for a woman managing personal or family health.
    0.50,  # 4: Arts/Entertainment/Recreation - gyms, parks, and cultural outings,
           #    supported by a high-income area and a work-life balance mindset.
    0.70,  # 5: Accommodation & Food - frequent work lunches, coffee runs, and social
           #    dining typical of busy professionals with disposable income.
]
```

### Neighborhood affinity

```python
# Preferences reflect my profile: a working-age woman in professional/scientific/
# management services, living in a high-income neighborhood, racial group "Other".

cbg_preferences = {
    'income': {
        # I live in a high-income area and work in professional services, so my
        # routine destinations (offices, client sites, services I'm used to)
        # tend to be in higher-income areas. This is a mild familiarity effect.
        'High': 1.2,
        # Medium-income areas are common, practical places for errands and
        # dining. I treat them as roughly neutral.
        'Medium': 1.05,
        # A slightly lower score for low-income areas. This reflects less routine
        # overlap with my work and home patterns. It is not avoidance, because I
        # still visit them for affordable options and specific needs.
        'Low': 0.9,
    },
    'race': {
        # Racial composition plays little role in where I go. Distance and the
        # type of place matter far more, so these values stay close to 1.0.
        'White': 1.0,
        'Black': 1.0,
        # A small boost for "Other" areas. These often have community spaces,
        # cultural businesses and food tied to my own background.
        'Other': 1.1,
    }
}
```

### Exploration and return

```python
# Exploration probabilities based on visited count (S)
# S=1-4, S=5-9, S=10-14, S=15-19, S=20-24, S>=25
# I'm a working-age woman in professional/scientific/management services.
# Early in the week my trips are anchored by core places: home-area grocery
# store, my office, maybe a gym or daycare. So even at S=1-4 I return fairly often.
# Professional work brings client meetings, varied lunch spots and errands.
# A high-income neighborhood also gives me options and means to try new venues,
# so exploration stays noticeable as the week goes on.
# With ~50 visits per week, the chance of trying a new place declines gradually
# but never vanishes. I still try new restaurants, shops or services late in the week.
exploration_probs = [0.62, 0.48, 0.38, 0.31, 0.26, 0.22]

# My job likely involves commuting, sometimes to client sites, and I probably
# have access to a car in a higher-income area, so distance deters me slightly
# less than a typical resident.
# Household and errand responsibilities still keep many trips local,
# so the value stays close to 1.0.
alpha_multiplier = 0.9
```

## T09

`NYC_1600` · High home-CBG income · Other · Over 60 years

### POI-category preferences

```python
# Profile: Male, over 60, works in public administration, lives in a
# high-income, high-education neighborhood.
# Scores reflect intrinsic interests, not just what is abundant nearby.

scores = [
    0.6,   # 0: Retail/Transportation - regular errands, groceries and some
           #    commuting or transit use while still working; moderate-high need.
    0.65,  # 1: Others - public administration work often involves government
           #    offices and civic, religious or professional services; also
           #    personal services (banks, salons) that older residents use often.
    0.2,   # 2: Educational Services - no school-age children likely at this age;
           #    only occasional lectures or adult learning.
    0.75,  # 3: Health Care - over 60, so doctor visits, pharmacies and checkups
           #    are frequent and important.
    0.55,  # 4: Arts/Recreation - a well-educated, higher-income retiree-age
           #    person may enjoy parks, museums, golf or walking for health.
    0.5,   # 5: Food/Accommodation - dines out moderately with the means to do so,
           #    but less often than younger people; social meals with friends or family.
]
```

### Neighborhood affinity

```python
# Preferences for a male resident over 60, working in public administration,
# living in a high-income, highly educated neighborhood.

cbg_preferences = {
    # Income: I lean toward high-income areas because they're familiar and close
    # to home, and as an older adult I value well-maintained streets and calm
    # surroundings. My public administration job means I regularly visit
    # government offices, clinics and community services in middle- and
    # lower-income areas, so the effect is modest rather than strong.
    'income': {
        'High': 1.2,    # Familiar, near home, comfortable for daily errands
        'Medium': 1.05, # Many civic, medical and retail places I use are here
        'Low': 0.9      # Slightly less frequent, mostly because these areas are farther from my routine
    },

    # Race: The racial makeup of a neighborhood doesn't drive where I go.
    # I choose places by purpose, distance and convenience. Public service work
    # involves serving all communities, and I value an inclusive city.
    # All values are 1.0, meaning no effect.
    'race': {
        'White': 1.0,
        'Black': 1.0,
        'Other': 1.0
    }
}
```

### Exploration and return

```python
# Exploration probabilities based on visited count (S)
# S=1-4, S=5-9, S=10-14, S=15-19, S=20-24, S>=25
# As a man over 60 still working in public administration, my week is anchored by
# a few core places: my office, a grocery store near home, and a regular clinic or pharmacy.
# I return to these often early in the week, so early exploration is moderate, not extreme.
# Living in a high-income, well-educated area, I still try new restaurants, cultural venues
# and errands, so the decline in exploration is gradual and never drops to zero.
# At my age, routines are fairly settled, so exploration is a bit lower than for a younger person.
exploration_probs = [0.60, 0.46, 0.36, 0.29, 0.24, 0.20]

# Older age means I'm less willing to travel far. I mostly stay near home and work,
# especially for routine errands and health care. A high income (car or taxi access)
# offsets this a little, so distance sensitivity is only moderately above typical.
alpha_multiplier = 1.25
```

## T10

`NYC_2020` · Medium home-CBG income · White · Under 18 years

### POI-category preferences

```python
# Profile: male teenager (under 18) living in a medium-income, highly educated neighborhood.
# He has a part-time job in finance, insurance or real estate (e.g., a clerical or office assistant role).

# 0: Retail/Transportation - Teens shop at malls and convenience stores and rely on
#    public transit or rides to get around, so interest is moderately high.
# 1: Others - Includes offices for his part-time job, plus places of worship and
#    personal services. Moderate interest.
# 2: Educational Services - School is the main daily destination for anyone under 18.
#    The highly educated neighborhood reinforces the priority on academics. Highest score.
# 3: Health Care - Young and generally healthy, with only occasional checkups.
#    Low interest.
# 4: Arts, Entertainment & Recreation - Sports, gyms, parks, movies and hanging out
#    with friends are major teen activities. High interest.
# 5: Accommodation & Food Services - Fast food, cafes and eating out with friends are
#    common. Lodging is irrelevant at this age. Fairly high interest.

scores = [0.6, 0.4, 0.95, 0.15, 0.8, 0.65]
```

### Neighborhood affinity

```python
# Preferences for a teenage male (under 18) from a medium-income, highly educated neighborhood.
# The job sector (finance/insurance/real estate) is likely a household or part-time context,
# so it only slightly shapes my destination choices.

cbg_preferences = {
    'income': {
        # Mild draw toward higher-income areas, which often have malls, nicer parks
        # and recreation facilities that teens like to visit.
        'High': 1.1,
        # Most of my daily life (school, friends, home) is in medium-income areas
        # like mine, so these feel familiar and convenient.
        'Medium': 1.1,
        # Slightly less likely, mostly because these areas are less familiar and
        # parents may limit where a minor travels. This is not a strong aversion.
        'Low': 0.9,
    },
    'race': {
        # A neighborhood's racial composition is not a legitimate reason to pick
        # or avoid a destination. My choices are driven by the place itself,
        # distance, friends and activities, so every value is neutral.
        'White': 1.0,
        'Black': 1.0,
        'Other': 1.0,
    }
}
```

### Exploration and return

```python
# Exploration probabilities based on visited count (S)
# S=1-4, S=5-9, S=10-14, S=15-19, S=20-24, S>=25
# As a minor (under 18), my week is anchored by school, home-area stores and maybe a part-time
# or after-school activity linked to the finance/real-estate sector. Early in the week I keep
# returning to school and a couple of core spots, so early exploration is high but not extreme.
# My routine is fairly structured, and I depend on parents, walking or transit to get around.
# Over ~50 visits my set of distinct places stays moderate. Exploration declines gradually,
# but I still try new places (a new food spot, a shop at the mall, a friend's hangout or a park),
# so the probability stays noticeable even when S is large.
exploration_probs = [0.62, 0.48, 0.38, 0.31, 0.26, 0.22]

# Without a driver's license, I am limited to walking, biking, transit or rides from family.
# Distance therefore discourages me more than it does a typical adult.
# A medium-income neighborhood means no special access to far-flung travel, so I mostly stay local.
alpha_multiplier = 1.3
```

## T11

`NYC_1360` · Medium home-CBG income · White · 18 to 60 years

### POI-category preferences

```python
# Profile: White male, aged 18-60, working in professional/scientific/management services,
# living in a highly educated, medium-income neighborhood.
# The scores reflect my own interests, not simply what is abundant near home.

scores = [
    0.6,  # 0: Retail/Transport/Warehousing - regular shopping for groceries and goods,
          #    plus transit use for commuting. Moderate-to-high need.
    0.7,  # 1: Others - covers offices, business services and similar places.
          #    Professional/management work means frequent visits to workplaces and client sites.
    0.3,  # 2: Educational Services - an educated neighborhood suggests some interest in
          #    lectures, workshops or professional development, but I'm not a student.
    0.3,  # 3: Health Care - a working-age adult visits mainly for occasional checkups,
          #    so low-to-moderate need.
    0.6,  # 4: Arts/Entertainment/Recreation - gyms, parks, museums and events are typical
          #    leisure for an educated professional on evenings and weekends.
    0.7,  # 5: Accommodation & Food - frequent work lunches, coffee runs and dining out
          #    with colleagues or friends. Strong draw.
]
```

### Neighborhood affinity

```python
# My profile: working-age white male in professional, scientific, and management
# services, living in a medium-income, highly educated neighborhood.

cbg_preferences = {
    # Income: My work and errands tend to take me to business districts and
    # mixed-use areas, which skew medium-to-high income. Places in my own
    # medium-income neighborhood type feel familiar and practical. I don't
    # actively avoid lower-income areas, so their multiplier stays close to
    # neutral. The differences are kept modest because distance and type of
    # place matter much more to my choices.
    'income': {
        'High': 1.15,   # professional offices, client sites, some dining and shopping
        'Medium': 1.1,  # familiar, practical, similar to home
        'Low': 0.95     # a slight drop from fewer work-related destinations, not avoidance
    },

    # Race: The racial makeup of a neighborhood doesn't factor into where I
    # choose to go. I choose destinations by what they offer, how far they are,
    # and convenience. All values are neutral.
    'race': {
        'White': 1.0,
        'Black': 1.0,
        'Other': 1.0
    }
}
```

### Exploration and return

```python
# Exploration probabilities based on visited count (S)
# S=1-4, S=5-9, S=10-14, S=15-19, S=20-24, S>=25
# As a working-age professional (scientific/management services), my week is anchored
# by home, the office and a couple of regular stores, so even early on I return often.
# I live in a high-education, medium-income area, so I have moderate curiosity:
# client sites, new lunch spots, errands and weekend recreation keep some exploration going.
# Over ~50 visits, my exploration declines gradually but never vanishes.
exploration_probs = [0.62, 0.48, 0.38, 0.31, 0.26, 0.22]

# I'm a mobile adult professional, likely with a car or transit access, and I sometimes
# travel for work and leisure. Distance matters slightly less to me than to a typical
# resident, but I still prefer convenient places for routine errands.
alpha_multiplier = 0.9
```

## T12

`NYC_0663` · Medium home-CBG income · White · Over 60 years

### POI-category preferences

```python
# Profile: Female, over 60, white, working in professional/scientific/management/admin services,
# living in a medium-income, lower-education neighborhood.

# 0: Wholesale & Retail Trade, Transportation and Warehousing
#    Regular errands like groceries, pharmacy and household goods, plus using transit.
#    Shopping is a steady part of daily routines for older adults.
# 1: Others
#    Personal services, religious organizations, banks, offices and civic places.
#    My professional/admin job also ties me to office-type and service locations.
# 2: Educational Services
#    I have no school-age children and am unlikely to be enrolled in school.
#    Occasional library visits or community classes only.
# 3: Health Care and Social Assistance
#    Doctor visits, check-ups and senior or social services rise with age,
#    so this is a high intrinsic priority.
# 4: Arts, Entertainment, and Recreation
#    Moderate interest in parks, gardens, museums and light fitness or walking groups
#    for social connection and wellbeing.
# 5: Accommodation and Food Services
#    Occasional meals out or coffee with friends, mostly budget-conscious
#    given a medium-income area.

scores = [0.75, 0.6, 0.15, 0.8, 0.45, 0.5]
```

### Neighborhood affinity

```python
# Profile: White female, over 60, working in professional/scientific/management services,
# living in a medium-income, lower-education neighborhood.
#
# Income logic:
# - Medium income matches my home neighborhood, so those destinations feel familiar
#   and convenient. I give them a slight boost.
# - High-income areas often have well-kept health care, cultural venues and services
#   that suit an older professional, so they get a mild boost.
# - Low-income areas get a small reduction. This reflects familiarity and routine,
#   not avoidance. I stay close to neutral because the type of place and its distance
#   matter much more to me.
#
# Race logic:
# - I set all values to neutral (1.0). A neighborhood's racial makeup has no bearing
#   on where I shop, get health care or spend my free time.
cbg_preferences = {
    'income': {'High': 1.1, 'Medium': 1.1, 'Low': 0.9},
    'race': {'White': 1.0, 'Black': 1.0, 'Other': 1.0}
}
```

### Exploration and return

```python
# Exploration probabilities based on visited count (S)
# S=1-4, S=5-9, S=10-14, S=15-19, S=20-24, S>=25
# As a woman over 60, likely semi-retired or working part-time in professional/admin services,
# my week centers on a few core places: home-area grocery store, pharmacy/clinic, maybe the office,
# church or community spots. Early in the week I still visit new venues (errands, appointments),
# but I return often to familiar ones. My routine is fairly stable, so exploration declines
# steadily. I still try an occasional new shop, restaurant or social-assistance venue.
exploration_probs = [0.55, 0.42, 0.32, 0.26, 0.22, 0.18]

# Older age makes travel more effortful (less driving at night, fatigue, mobility limits),
# and a medium-income, lower-education neighborhood suggests reliance on local options.
# Distance therefore deters me somewhat more than a typical resident.
alpha_multiplier = 1.3
```

## T13

`NYC_1781` · Medium home-CBG income · Black · Under 18 years

### POI-category preferences

```python
# Profile: Black male, under 18, living in a medium-income, highly educated neighborhood.
# As a minor, my daily life centers on school. My job sector (educational services /
# health care / social assistance) points the same way, probably a part-time or
# volunteer role at a school, tutoring center, or community program.
# These scores reflect intrinsic interests, not just what happens to be nearby.

scores = [
    0.45,  # 0: Retail/Transportation - occasional shopping (clothes, games, snacks) and
           #    using transit to get around, since I likely can't drive much yet.
    0.35,  # 1: Others - miscellaneous places like religious or community centers,
           #    visited sometimes with family.
    0.95,  # 2: Educational Services - school is my main daily destination, reinforced
           #    by an education-related job and a neighborhood that values education.
    0.30,  # 3: Health Care & Social Assistance - occasional doctor/dentist visits,
           #    plus possible youth programs or volunteering tied to my job sector.
    0.75,  # 4: Arts, Entertainment & Recreation - teens are drawn to sports, parks,
           #    gyms, movies, and hanging out with friends.
    0.65,  # 5: Accommodation & Food Services - fast food, cafes, and quick bites
           #    with friends after school are a common teen activity.
]
```

### Neighborhood affinity

```python
# Preferences for a Black male teenager (under 18) living in a medium-income,
# highly educated neighborhood. My daily destinations (school, after-school
# programs, clinics, hangout spots) are shaped mostly by distance, transit,
# and what my family and friends do, not by neighborhood demographics.
# So all scores stay close to 1.0, with only small adjustments.

cbg_preferences = {
    'income': {
        # Medium-income areas match my home neighborhood. They feel familiar,
        # and places there are usually affordable on a teen's budget.
        'Medium': 1.1,
        # High-income areas often have good schools, libraries, and
        # enrichment programs, which my educated home context values.
        # Higher prices make it roughly a wash.
        'High': 1.0,
        # I'm slightly less likely to go to low-income areas, mainly because
        # they are less often part of my routine routes. It's a small effect.
        'Low': 0.95
    },
    'race': {
        # Racial composition matters little to me. There is a mild
        # familiarity effect: friends, family, church, and community
        # programs are more likely to be in places where my social network is.
        'Black': 1.1,
        # Neutral. I go to diverse schools and activities.
        'White': 1.0,
        # Neutral. Mixed and other neighborhoods are equally fine.
        'Other': 1.0
    }
}
```

### Exploration and return

```python
# Exploration probabilities based on visited count (S)
# S=1-4, S=5-9, S=10-14, S=15-19, S=20-24, S>=25
# As a teenager (under 18), my week is anchored by school and home routines,
# so early trips often loop back to a few core places (school, a nearby store,
# a friend's place or practice). Even so, I still try a fair number of new spots
# with friends, like food places, parks and recreation venues.
# With about 50 visits in the week, my chance of picking a new place drops
# gradually as my set of visited places grows. It never vanishes, because
# hanging out with friends keeps adding new venues.
exploration_probs = [0.55, 0.42, 0.32, 0.25, 0.20, 0.16]

# I can't drive and depend on walking, biking, transit or rides from family,
# so distance limits where I go more than it does for a typical adult resident.
# My neighborhood has medium income and high education, which gives me some
# access to rides and transit, so the effect is moderately stronger, not extreme.
alpha_multiplier = 1.35
```

## T14

`NYC_0048` · Medium home-CBG income · Black · 18 to 60 years

### POI-category preferences

```python
# Profile: Black woman, aged 18-60, working in the Information sector (tech/media/telecom),
# living in a highly educated, middle-income neighborhood.
# Scores reflect intrinsic interests, not simply what is abundant nearby.

scores = [
    0.6,   # 0: Retail/Transportation - regular shopping for groceries and household needs,
           #    plus commuting through transit hubs. Moderate-to-high everyday relevance.
    0.7,   # 1: Others - professional/business services, offices, coworking spaces, and personal
           #    services (salons, gyms, etc.). An Information-sector job often means office-type
           #    destinations, so relevance is high.
    0.35,  # 2: Educational Services - a highly educated neighborhood suggests some interest in
           #    workshops, libraries, or continuing education, but not a daily destination.
    0.45,  # 3: Health Care - routine checkups and wellness visits matter for adult women,
           #    but these are occasional rather than frequent trips.
    0.55,  # 4: Arts/Entertainment/Recreation - a working professional with medium income likely
           #    enjoys cultural events, fitness, concerts, and creative venues, which fit the
           #    information/media milieu.
    0.75,  # 5: Accommodation & Food - frequent café visits, lunches near work, and dining out
           #    socially. A strong part of an urban professional lifestyle.
]
```

### Neighborhood affinity

```python
# Preferences for a Black woman, aged 18-60, working in the Information sector,
# living in a medium-income, highly educated neighborhood.
# Scores are multipliers relative to an otherwise identical destination.
# I keep them close to 1.0 because distance and type of place matter more
# to my choices than neighborhood demographics.

cbg_preferences = {
    'income': {
        # Information-sector work and a highly educated home area mean I often
        # go to commercial and tech hubs, cafes, and cultural venues. These
        # tend to be in higher-income areas, so a slight boost.
        'High': 1.1,
        # Matches my home neighborhood. Familiar, comfortable, and
        # convenient for daily errands. The highest score.
        'Medium': 1.15,
        # I still visit for family, friends, community spots, and
        # affordable shopping. Only a slight reduction from fewer
        # amenities of the kinds I usually look for.
        'Low': 0.9
    },
    'race': {
        # Majority-White areas: neutral to slightly lower. Many of my work
        # and leisure destinations are there, but I may sometimes feel less
        # at ease.
        'White': 0.95,
        # Majority-Black areas: a mild boost. Familiarity, social and family
        # ties, community institutions, and businesses I like to support.
        'Black': 1.15,
        # Racially mixed or other-majority areas: diverse neighborhoods often
        # feel welcoming and have varied food and culture. Neutral to
        # slightly positive.
        'Other': 1.05
    }
}
```

### Exploration and return

```python
# Exploration probabilities based on visited count (S)
# S=1-4, S=5-9, S=10-14, S=15-19, S=20-24, S>=25
# As a working-age woman in the Information sector, my week is anchored by a few
# core places (home-area store, office/co-working spot, a regular cafe), so even
# early in the week I often return to them rather than always picking a new venue.
# Living in a well-educated, medium-income area, I still try new restaurants,
# events and shops fairly often. My exploration declines gradually as my weekly
# set grows, but stays noticeable even late in a ~50-visit week.
exploration_probs = [0.62, 0.50, 0.40, 0.33, 0.28, 0.24]

# Information-sector work gives me some schedule flexibility and comfort travelling
# across the city for work, social and cultural activities. With a medium income,
# though, travel cost and time still matter somewhat. So distance deters me slightly
# less than it does a typical resident.
alpha_multiplier = 0.9
```

## T15

`NYC_0417` · Medium home-CBG income · Black · Over 60 years

### POI-category preferences

```python
# Profile: Female, over 60, works in "Other services" (e.g., personal care, religious/civic orgs, repair),
# lives in a highly educated, medium-income neighborhood.

scores = [
    0.65,  # 0: Retail/Trade/Transport - regular errands like groceries, pharmacy and shopping,
           #    plus reliance on transit; a steady part of daily routines.
    0.70,  # 1: Others - my job sector (other services) and community/religious/civic organizations,
           #    which are often central to social life for older adults.
    0.20,  # 2: Educational Services - past typical schooling age; occasional interest in
           #    lifelong learning or library programs, consistent with a highly educated area.
    0.80,  # 3: Health Care & Social Assistance - frequent medical appointments, check-ups and
           #    senior/social services become increasingly important after 60.
    0.45,  # 4: Arts/Entertainment/Recreation - moderate interest in cultural events, parks,
           #    museums or gentle recreation; an educated neighborhood supports this somewhat.
    0.40,  # 5: Accommodation & Food - occasional dining out with family or friends; a medium income
           #    supports modest rather than frequent restaurant visits.
]
```

### Neighborhood affinity

```python
# Profile: Black woman, over 60, working in "other services" (e.g., personal care,
# repair, religious/civic organizations), living in a medium-income,
# well-educated neighborhood.
#
# These are modest multipliers. Distance and the type of place matter much more
# to my choices than neighborhood composition. All values stay near 1.0.

cbg_preferences = {
    'income': {
        # Medium-income areas feel most like home. They are affordable,
        # familiar, and match my everyday routines (shopping, church, clinics).
        'Medium': 1.15,
        # High-income areas are fine for occasional trips (specialty healthcare,
        # cultural venues). Prices and a sense of not quite fitting in make them
        # slightly less frequent than medium areas, but they are still welcome.
        'High': 1.0,
        # Low-income areas often hold useful services and community ties. As an
        # older woman I may be a little more cautious about some unfamiliar areas,
        # so this is only a slight reduction.
        'Low': 0.9,
    },
    'race': {
        # Neighborhoods with a strong Black community presence often hold my
        # church, social networks, familiar businesses (salons, restaurants) and
        # long-standing friendships. Familiarity and comfort draw me a bit more.
        'Black': 1.2,
        # Predominantly White areas get a neutral weight. I go wherever the
        # services I need are, especially health care and shopping.
        'White': 0.95,
        # Diverse or other-majority areas are neutral and comfortable for me.
        'Other': 1.0,
    }
}
```

### Exploration and return

```python
# Exploration probabilities based on visited count (S)
# S=1-4, S=5-9, S=10-14, S=15-19, S=20-24, S>=25
# As a woman over 60 working in "other services" (e.g., personal care, religious/civic orgs),
# my week is anchored by routine: workplace, church/community org, a familiar grocery store,
# pharmacy and clinic visits. Early in the week I still reach several distinct places
# (work, store, doctor, church), but I also go back to my core spots repeatedly.
# As my set of visited places grows, I mostly cycle among trusted venues. Exploration
# declines gradually, but I still occasionally try a new shop, eatery or community event.
exploration_probs = [0.55, 0.40, 0.30, 0.23, 0.18, 0.14]

# Older age means less tolerance for long trips (possible reliance on transit, fatigue,
# preference for nearby familiar services). The medium-income neighborhood offers decent
# access to retail and health care close to home, so distance deters me somewhat more
# than it does a typical resident.
alpha_multiplier = 1.3
```

## T16

`NYC_1949` · Medium home-CBG income · Other · Under 18 years

### POI-category preferences

```python
# Profile: male, under 18, living in a medium-income, medium-education neighborhood.
# Listed job sector: professional/scientific/management/admin/waste services. At my age
# this is most likely a part-time or entry-level role (e.g., office help or clerical work),
# so it adds some "Others" activity but does not dominate my routine.

scores = [
    0.5,   # 0: Retail/Transportation - I shop for snacks, clothes and games, and rely on transit since I may not drive yet.
    0.55,  # 1: Others - covers the part-time job sites (offices, services), religious and community places, and misc errands.
    0.9,   # 2: Educational Services - school is my primary daily destination, plus libraries and tutoring.
    0.15,  # 3: Health Care - young and generally healthy, so only occasional doctor or dentist visits.
    0.75,  # 4: Arts/Entertainment/Recreation - sports, parks, gyms, movies and hanging out with friends matter a lot at my age.
    0.6,   # 5: Food Services - fast food and cafes with friends after school or work, with a moderate budget.
]
```

### Neighborhood affinity

```python
# Profile: male teenager (under 18), living in a medium-income, medium-education neighborhood.
# As a minor, my trips are mostly to school, friends' homes, parks, fast food spots and
# shopping areas. They are usually within reach by walking, biking, transit or a parent's ride.
# The listed job sector most likely reflects my household rather than my own work.

cbg_preferences = {
    'income': {
        # Higher-income areas often have nicer malls, recreation centers and entertainment.
        # These appeal to a teen, but costs are higher and I'm on a limited budget,
        # so this is only a slight boost.
        'High': 1.05,
        # Medium-income areas match where I live, go to school and hang out with friends.
        # Familiarity and comfort make these the most likely destinations.
        'Medium': 1.15,
        # Low-income areas offer affordable food and shops, which suits a teen's budget.
        # Parents may be a bit more cautious about where I go, so this is slightly below neutral.
        'Low': 0.95
    },
    'race': {
        # A neighborhood's racial makeup isn't a meaningful factor in where I choose to go.
        # My choices are driven by friends, school, activities and convenience.
        # So scores stay at or near neutral.
        'White': 1.0,
        'Black': 1.0,
        # A very small familiarity effect: family, community or cultural ties
        # (e.g., relatives, community centers) may draw me slightly more often.
        'Other': 1.05
    }
}
```

### Exploration and return

```python
# Exploration probabilities based on visited count (S)
# S=1-4, S=5-9, S=10-14, S=15-19, S=20-24, S>=25
# As a minor (under 18), my week is anchored by a few core places: school,
# home-area stores, maybe a part-time/after-school job in a professional services office.
# Early in the week I keep cycling between these anchors, so exploration starts
# moderate, not extremely high. Teens are still curious (new food spots, parks,
# friends' hangouts), so exploration declines gradually rather than collapsing.
# Even with many places visited, I still try new spots now and then.
exploration_probs = [0.55, 0.42, 0.32, 0.25, 0.20, 0.16]

# Being under 18, I likely can't drive and depend on walking, biking, transit,
# or rides from family. A medium-income neighborhood suggests no car of my own.
# So distance discourages me more strongly than it does a typical adult resident.
alpha_multiplier = 1.3
```

## T17

`NYC_0201` · Medium home-CBG income · Other · 18 to 60 years

### POI-category preferences

```python
# Profile: Female, aged 18-60, working in public administration,
# living in a high-education, medium-income neighborhood.
# Scores reflect my own interests, not simply what is abundant nearby.

scores = [
    0.6,  # 0: Retail/Transportation - regular shopping for groceries and household needs,
          #    plus commuting to a government office on public transit.
    0.5,  # 1: Others - public administration work ties me to civic and government buildings
          #    and services, along with miscellaneous errands.
    0.4,  # 2: Educational Services - a high-education neighborhood suggests I value
          #    learning (courses, libraries, possibly children's schools), but it is
          #    not a daily destination.
    0.4,  # 3: Health Care - routine checkups and wellness visits. They are occasional
          #    rather than frequent, even though clinics are common nearby.
    0.6,  # 4: Arts/Entertainment/Recreation - a stable office schedule leaves evenings
          #    and weekends free for parks, gyms, museums, and cultural events.
    0.7,  # 5: Food Services - lunches near work, after-work dinners, and coffee
          #    with friends make this a frequent part of my mobility.
]
```

### Neighborhood affinity

```python
# Profile: Female, working age (18-60), public administration employee,
# living in a highly educated, medium-income neighborhood.

cbg_preferences = {
    'income': {
        # Many government offices, civic centers and professional services sit
        # in higher-income or downtown areas, so I visit them somewhat often.
        'High': 1.1,
        # My home neighborhood is medium income, so these areas feel most
        # familiar for errands, dining and recreation.
        'Medium': 1.15,
        # Public-sector work often involves serving communities of all income
        # levels (social services, permits, outreach). I have no reason to
        # avoid these areas, so this stays close to neutral.
        'Low': 0.95
    },
    'race': {
        # Racial composition shouldn't drive where I go. Distance and the type
        # of place matter far more, so all values stay near 1.0.
        'White': 1.0,
        'Black': 1.0,
        # A very slight familiarity effect: communities that share my
        # background may have cultural shops, food or services I seek out.
        'Other': 1.05
    }
}
```

### Exploration and return

```python
# Exploration probabilities based on visited count (S)
# S=1-4, S=5-9, S=10-14, S=15-19, S=20-24, S>=25
# As a working-age woman in public administration, my week is anchored by
# fixed routines: home, my office, a nearby grocery store, and perhaps a
# clinic or a child's school. Early in the week I still try new venues
# (errands, lunch spots near work), but I also return often to my core places.
# My neighborhood has a high education level and medium income, which suggests
# moderate curiosity: some new cafes, recreation or cultural spots on evenings
# and weekends. Exploration declines gradually as my set of places grows, but
# I keep a noticeable share of new-venue trips through the week.
exploration_probs = [0.62, 0.48, 0.38, 0.30, 0.25, 0.21]

# Public-sector work means a fairly regular schedule and commute, and
# balancing work with household tasks makes me prefer convenient nearby
# venues. I am still willing to travel moderately for leisure or services,
# so my distance sensitivity is only slightly above a typical resident's.
alpha_multiplier = 1.1
```

## T18

`NYC_0534` · Medium home-CBG income · Other · Over 60 years

### POI-category preferences

```python
# Profile: Female, over 60, works in "Other services" (e.g., personal care, repair, religious/civic orgs),
# living in a highly educated, middle-income neighborhood.

# 0: Wholesale & Retail / Transportation: regular grocery and household shopping,
#    plus some reliance on transit at this age. Moderately high need.
# 1: Others: my job sector is "Other services", so commuting and work activity happen here.
#    Also covers personal services, religious and civic organizations seniors often use.
# 2: Educational Services: no school-age children at this stage. Some interest in lifelong
#    learning, libraries, or classes, consistent with a highly educated area. Low to moderate.
# 3: Health Care & Social Assistance: being over 60 means more frequent doctor visits,
#    pharmacies, and possibly senior/social services. High intrinsic need.
# 4: Arts, Entertainment & Recreation: retirees or near-retirees often enjoy museums,
#    parks, theaters, and community recreation, especially with higher education. Moderate.
# 5: Accommodation & Food Services: occasional dining out with friends or family on a
#    medium income, but not a daily habit. Moderate.

scores = [0.65, 0.75, 0.2, 0.7, 0.45, 0.4]
```

### Neighborhood affinity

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

### Exploration and return

```python
# Exploration probabilities based on visited count (S)
# S=1-4, S=5-9, S=10-14, S=15-19, S=20-24, S>=25
# As a woman over 60 still working in "other services" (e.g., personal care, religious or civic
# organizations), my week is anchored by a few core places: work, a nearby grocery store,
# a clinic or pharmacy, and church or community groups.
# Early in the week I explore fairly often, but I also return to these anchors repeatedly.
# Older adults tend to have smaller, more routine activity spaces, so my exploration declines
# a bit faster than average.
# Living in a well-educated, middle-income area keeps me socially active (classes, cultural
# outings, errands), so I still try new venues now and then even late in the week.
exploration_probs = [0.55, 0.40, 0.30, 0.23, 0.18, 0.14]

# My age makes long trips more tiring, and I likely drive or use transit less, so I favor
# nearby venues, especially for routine errands and health care.
# Work and social ties still take me somewhat farther at times, so the effect is moderate.
alpha_multiplier = 1.3
```

## T19

`NYC_0969` · Low home-CBG income · White · Under 18 years

### POI-category preferences

```python
# Profile: Female, under 18, White, living in a low-income, medium-education neighborhood.
# My listed job sector is educational services / health care and social assistance.
# At my age this most likely means I'm a student, or have a part-time, volunteer, or
# trainee role in a school, tutoring center, or care setting.
# The neighborhood vibe is dominated by health care POIs, but I base these scores on
# my intrinsic interests, not on what happens to be nearby.

scores = [
    0.55,  # 0: Retail/Trade/Transportation - shopping trips with family or friends,
           #    and transit to get around since I'm too young to drive much.
           #    Moderate, partly limited by a low household budget.
    0.30,  # 1: Others - miscellaneous services (religious, personal care, etc.).
           #    Occasional visits, usually with family.
    0.95,  # 2: Educational Services - school is my main daily destination as a minor,
           #    and my job sector reinforces this (tutoring, school programs).
    0.45,  # 3: Health Care & Social Assistance - occasional checkups, plus some
           #    involvement through my sector (e.g., volunteering at youth or social
           #    programs). Not a primary leisure interest for a teenager.
    0.70,  # 4: Arts, Entertainment & Recreation - parks, sports, community centers,
           #    and movies are key leisure spots for teens, especially low-cost options.
    0.60,  # 5: Accommodation & Food Services - fast food and cafes for hanging out
           #    with friends. Fairly frequent but budget-constrained.
]
```

### Neighborhood affinity

```python
# Profile: a female teenager (under 18) living in a low-income, medium-education
# neighborhood, connected to the education/health care/social services sector
# (likely through school, a part-time job, or volunteering).
#
# Income logic:
# - As a minor, I mostly travel to places I can reach easily and afford, like
#   school, after-school programs, clinics, and inexpensive hangouts. These are
#   often in neighborhoods similar to my own, so low- and medium-income areas
#   get a slight boost from familiarity and affordability.
# - Higher-income areas can have better-funded libraries, youth programs, and
#   recreation, but they are often less affordable or harder to reach without a
#   car. They sit near neutral, slightly below my familiar areas.
# - All differences are kept small. Distance and the type of place matter far
#   more to me than the income level of the neighborhood.
#
# Race logic:
# - A neighborhood's racial composition is not a legitimate reason for me to
#   prefer or avoid a destination. When choosing a school, clinic, park, or
#   restaurant, I care about the place itself, not who lives around it.
# - All racial categories are therefore set to a neutral 1.0.

cbg_preferences = {
    'income': {
        'High': 0.95,    # slightly less accessible or affordable, nearly neutral
        'Medium': 1.05,  # affordable, varied youth-oriented options
        'Low': 1.05      # familiar and close to home
    },
    'race': {
        'White': 1.0,    # neutral: racial composition does not affect my choices
        'Black': 1.0,    # neutral
        'Other': 1.0     # neutral
    }
}
```

### Exploration and return

```python
# Exploration probabilities based on visited count (S)
# S=1-4, S=5-9, S=10-14, S=15-19, S=20-24, S>=25
# As a teenager under 18, my week is anchored by a few core places: home, school,
# maybe a part-time/volunteer spot (education/health/social assistance sector),
# and a nearby store. Early on I still explore a fair amount (new shops, a friend's
# place, a park or fast-food spot), but I repeatedly return to school and close-by places.
# Because I live in a low-income area and likely depend on rides, walking or transit,
# my set of distinct places stays fairly small. Exploration declines gradually,
# though some curiosity remains for new hangouts, food places, and recreation with friends.
exploration_probs = [0.60, 0.45, 0.34, 0.26, 0.21, 0.17]

# I am a minor without a driver's license and live in a low-income neighborhood,
# so I rely on walking, biking, transit, or parents/friends for rides.
# Distance therefore discourages me more than it does a typical adult resident,
# and most of my trips stay close to home and school.
alpha_multiplier = 1.4
```

## T20

`NYC_1305` · Low home-CBG income · White · 18 to 60 years

### POI-category preferences

```python
# Profile: Male, 18-60, White, construction worker, living in a low-income but
# highly educated neighborhood. Scores reflect intrinsic interests, not just
# what happens to be abundant nearby.

scores = [
    0.75,  # 0: Wholesale & Retail, Transportation & Warehousing - construction work means
           #    frequent trips to hardware/building supply stores, depots and job-site logistics;
           #    also routine grocery and retail errands on a modest budget.
    0.60,  # 1: Others - job sites, repair shops, personal and auto services, and other
           #    miscellaneous places tied to daily trade work and errands.
    0.15,  # 2: Educational Services - low personal need; maybe occasional trade
           #    certification or safety training courses.
    0.35,  # 3: Health Care & Social Assistance - physically demanding job brings occasional
           #    clinic, physio or urgent-care visits, but not a frequent destination.
    0.50,  # 4: Arts, Entertainment & Recreation - moderate interest in gyms, sports, parks
           #    and games after work or on weekends, limited by budget.
    0.70,  # 5: Accommodation & Food Services - early shifts and on-site work drive frequent
           #    quick meals, coffee runs, diners, and after-work bars with the crew.
]
```

### Neighborhood affinity

```python
# Preferences for a working-age construction worker living in a low-income,
# highly educated neighborhood.

cbg_preferences = {
    # Income: modest effects only, driven by routine, cost and work rather than
    # any aversion to a particular kind of area.
    # - Low: My home neighborhood is low-income, so my everyday places (cheaper
    #   food, hardware and supply stores, familiar spots) are likely in similar
    #   areas. Slightly above neutral.
    # - Medium: Mixed-income areas often have big-box stores, supply yards and
    #   affordable restaurants that suit my job and budget. Slightly above neutral.
    # - High: Construction and renovation jobs often take me into wealthier areas,
    #   but pricier shops and dining make those areas a bit less likely for my
    #   discretionary trips. Close to neutral.
    'income': {'High': 0.95, 'Medium': 1.05, 'Low': 1.05},

    # Race: Neutral across the board. The racial makeup of a neighborhood
    # shouldn't affect where I go. Distance, cost, and the type of place
    # are what matter, so I don't build in a racial preference.
    'race': {'White': 1.0, 'Black': 1.0, 'Other': 1.0}
}
```

### Exploration and return

```python
# Exploration probabilities based on visited count (S)
# S=1-4, S=5-9, S=10-14, S=15-19, S=20-24, S>=25
# Construction worker, working-age male. My week is anchored by home, job sites,
# a hardware/supply store and a regular food spot, so early trips often go back
# to those core places. Construction work does move me between different sites
# and supply yards, though, so I still pick up new venues steadily.
# Low-income neighborhood: I don't do much leisure "venue-hopping", so the chance
# of trying a new place drops gradually as my weekly set of places grows.
# Even late in the week, new job-related stops (suppliers, gas stations,
# lunch places near a new site) keep a noticeable share of trips exploratory.
exploration_probs = [0.62, 0.48, 0.38, 0.30, 0.25, 0.21]

# Construction work means I'm used to driving to job sites across the city,
# so distance deters me somewhat less than a typical resident. Limited income
# (fuel costs, long workdays) still favors nearby options for non-work errands.
# Net result: slightly below average distance sensitivity.
alpha_multiplier = 0.85
```

## T21

`NYC_1742` · Low home-CBG income · White · Over 60 years

### POI-category preferences

```python
# Profile: Male, over 60, White, working in transportation/warehousing/utilities,
# living in a low-income, medium-education neighborhood.

scores = [
    0.75,  # 0: Wholesale & Retail Trade, Transportation and Warehousing
           # My job sector is transportation/warehousing, so work trips likely go here.
           # Retail shopping for groceries and daily needs is also a routine errand.
    0.45,  # 1: Others
           # Misc. services (repair shops, religious sites, personal services, utilities offices)
           # are moderately relevant for an older resident's errands.
    0.10,  # 2: Educational Services
           # Over 60 with no school-age dependents likely, so there is little reason to visit schools.
    0.70,  # 3: Health Care and Social Assistance
           # At my age, regular doctor visits, pharmacy trips, and possibly social services
           # (given the low-income area) are a significant part of my mobility.
    0.35,  # 4: Arts, Entertainment, and Recreation
           # Some interest in parks, fishing spots, or local recreation, but limited by
           # budget and a working schedule.
    0.50,  # 5: Accommodation and Food Services
           # Diners, coffee shops, and quick meals during or after work shifts are
           # moderately frequent and budget-conscious.
]
```

### Neighborhood affinity

```python
# Profile: older (60+) White male, working in transportation/warehousing/utilities,
# living in a low-income, medium-education neighborhood.
#
# Income logic:
# - I'm most comfortable in places that feel like home. Low- and medium-income areas
#   have the familiar, affordable stores, diners and services I use day to day.
# - Medium-income areas are a modest step up. They often have good grocery stores,
#   clinics and pharmacies, which matter more at my age, so I score them slightly highest.
# - High-income areas tend to be pricier and less familiar to me, so I score them a bit lower.
#   The effect is mild, since I'll still go wherever a needed service is, such as a specialist doctor.
#
# Race logic:
# - At my age, habit and familiarity shape my routines. I lean slightly toward
#   neighborhoods that resemble the one I live in.
# - My work in transportation and warehousing puts me alongside a diverse workforce,
#   so racial composition is a weak factor for me. All values stay close to 1.0.
cbg_preferences = {
    'income': {'High': 0.9, 'Medium': 1.1, 'Low': 1.05},
    'race': {'White': 1.05, 'Black': 0.95, 'Other': 1.0}
}
```

### Exploration and return

```python
# Exploration probabilities based on visited count (S)
# S=1-4, S=5-9, S=10-14, S=15-19, S=20-24, S>=25
# As an older man (60+) in a low-income neighborhood, my routine is fairly anchored:
# home, a workplace or depot (transportation/warehousing), a nearby grocery store,
# and regular clinic or pharmacy visits. Early in the week I still try a few new
# venues, but I go back to my core places often. Over time I settle into habits,
# though errands and appointments still bring a steady trickle of new places.
exploration_probs = [0.55, 0.40, 0.30, 0.24, 0.19, 0.15]

# Being older, with limited income, I am more sensitive to distance than a typical
# resident. Travel costs, fatigue and possible mobility limits push me toward
# nearby venues. My transportation background means I am comfortable getting
# around, which slightly offsets this, so I choose a moderately elevated value.
alpha_multiplier = 1.3
```

## T22

`NYC_0784` · Low home-CBG income · Black · Under 18 years

### POI-category preferences

```python
# Profile: Black female, under 18, living in a low-income neighborhood with a high education level.
# Job sector is listed as public administration, likely a part-time job, internship, or youth program.

scores = [
    0.55,  # 0: Retail/Transportation - teens shop at stores and malls, and rely on public transit
           #    because they often can't drive. Budget limits are set by the low-income area.
    0.50,  # 1: Others - public administration work (government offices, civic programs),
           #    community and religious centers, and errands with family.
    0.95,  # 2: Educational Services - school is the main daily anchor for someone under 18,
           #    reinforced by the neighborhood's high education level (tutoring, libraries).
    0.30,  # 3: Health Care - occasional checkups and clinic visits, mostly infrequent.
    0.70,  # 4: Arts/Entertainment/Recreation - parks, sports, after-school activities,
           #    movies and hanging out with friends are central to teen social life.
    0.65,  # 5: Food Services - fast food, cafes and snack spots with friends after school,
           #    kept moderate by limited spending money.
]
```

### Neighborhood affinity

```python
# Preferences for a Black teenage girl (under 18) from a low-income but
# high-education home neighborhood, with an interest in public administration.
# Each score is a multiplier on choosing a destination: 1.0 = no effect.

cbg_preferences = {
    'income': {
        # As a minor I have limited spending money and rely on walking, transit,
        # or family for rides, so familiar low-income areas near home are the
        # most accessible and comfortable. Mixed-income areas often have the
        # schools, libraries and civic places I'd visit. High-income areas are
        # a little less familiar and more expensive, but not off-limits.
        'High': 0.9,
        'Medium': 1.1,
        'Low': 1.15,
    },
    'race': {
        # I lean slightly toward places where I feel a sense of community and
        # belonging, and teens tend to go where their friends and family go.
        # The effect is modest because my choices mostly depend on where school,
        # activities and services are, not on who lives there.
        'White': 0.95,
        'Black': 1.15,
        'Other': 1.0,
    },
}
```

### Exploration and return

```python
# Exploration probabilities based on visited count (S)
# S=1-4, S=5-9, S=10-14, S=15-19, S=20-24, S>=25
# As a teenage girl (under 18), my week is anchored by school, home, and a
# part-time/internship-type role in public administration. Early in the week I
# bounce between school, a corner store near home, and the office, so not every
# early trip is new. I still try new spots with friends (food places, shops,
# a park or rec center), but my routine and limited independence mean I settle
# into returning more as my set of visited places grows. The decline is gradual,
# and I keep a modest share of trips going to new venues even late in the week.
exploration_probs = [0.60, 0.45, 0.34, 0.27, 0.22, 0.18]

# Under 18 in a low-income neighborhood: I likely don't drive and rely on
# walking, transit, or rides from family, plus I have parental limits on how far
# I go. Distance therefore discourages me more strongly than it does a typical
# resident.
alpha_multiplier = 1.4
```

## T23

`NYC_0020` · Low home-CBG income · Black · 18 to 60 years

### POI-category preferences

```python
# Profile: Black female, 18-60, working in Construction, living in a low-income
# but highly educated neighborhood. Scores reflect intrinsic interests, not just
# what is abundant nearby.

scores = [
    0.75,  # 0: Wholesale/Retail/Transportation/Warehousing - construction work means
           #    frequent trips to hardware/material suppliers, plus routine shopping
           #    on a tight budget (discount and grocery stores) and transit use.
    0.45,  # 1: Others - miscellaneous services (auto repair, personal care, religious
           #    and community organizations) that matter in daily life.
    0.30,  # 2: Educational Services - the neighborhood values education, so there may be
           #    some interest in trade certifications or continuing education, but
           #    it is not a daily destination for a working adult.
    0.50,  # 3: Health Care & Social Assistance - a physically demanding job brings some
           #    need for clinics and physical care, and a low-income area makes
           #    social assistance services relevant.
    0.40,  # 4: Arts/Entertainment/Recreation - moderate leisure interest (parks, gyms,
           #    community events), limited by long work hours and budget.
    0.60,  # 5: Accommodation & Food Services - quick, affordable meals before or after
           #    early construction shifts, plus occasional social dining.
]
```

### Neighborhood affinity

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

### Exploration and return

```python
# Exploration probabilities based on visited count (S)
# S=1-4, S=5-9, S=10-14, S=15-19, S=20-24, S>=25
# As a working-age woman in construction, my week is anchored by a few core places:
# home-area stores, my job site or depot, and maybe childcare or family stops.
# Early in the week I still try new venues often, but I also go back to these anchors.
# Construction work can move me between job sites, supply yards and hardware stores,
# so new places keep appearing all week.
# A tighter budget (low-income neighborhood) makes me fall back on familiar, affordable
# spots as the week goes on, so exploration declines gradually.
# It never drops to near zero, because with ~50 visits I keep picking up new places.
exploration_probs = [0.62, 0.48, 0.38, 0.31, 0.26, 0.22]

# Construction work often requires commuting to different, sometimes distant, job sites,
# so long work trips are routine for me.
# But for everyday errands I am fairly cost- and time-constrained (lower-income area,
# long physical workdays), so I prefer nearby options for shopping, food and services.
# On balance, distance matters slightly more for me than for a typical resident.
alpha_multiplier = 1.1
```

## T24

`NYC_0383` · Low home-CBG income · Black · Over 60 years

### POI-category preferences

```python
# Profile: Black woman over 60, working in educational services / health care & social assistance,
# living in a low-income, low-education neighborhood.

scores = [
    0.60,  # 0: Retail/Transportation - regular trips for groceries, pharmacy items, and household
           #    necessities. Public transit is likely important on a limited income.
    0.55,  # 1: Others - churches, community organizations, personal services (salons, banks),
           #    and civic offices are central to social life for many older Black women.
    0.35,  # 2: Educational Services - some job-related trips if she works in a school setting,
           #    plus community classes or grandchildren's school events. Moderate interest overall.
    0.85,  # 3: Health Care & Social Assistance - the highest score. Her job sector likely brings her
           #    to clinics or social service sites, and at 60+ she has more frequent medical
           #    appointments and senior or social assistance needs.
    0.25,  # 4: Arts/Entertainment/Recreation - occasional visits to parks, senior recreation
           #    centers, or cultural events. Budget and age limit how often she goes.
    0.35,  # 5: Accommodation & Food - modest dining out, such as an occasional affordable meal
           #    with family or friends after church. Limited by income.
]
```

### Neighborhood affinity

```python
# Profile: Black woman over 60, working in education/health care/social assistance,
# living in a low-income, low-education neighborhood.
#
# Income logic:
# - Low-income areas are familiar to me. They are close to my community, church,
#   and social networks, and the prices are affordable on a modest or fixed income.
#   I lean slightly toward them.
# - Medium-income areas often have reliable grocery stores, clinics, and services
#   that older adults need. I am comfortable going there and slightly prefer them.
# - High-income areas can feel less welcoming and more expensive. I visit them
#   when necessary, but I feel a small hesitation.
#
# Race logic:
# - At my age, a sense of belonging, safety, and established community ties
#   (churches, community centers, familiar businesses) matters a lot. Majority-Black
#   areas carry a modest boost.
# - Mixed or "Other" areas are roughly neutral to me.
# - Predominantly White areas get a slight reduction, reflecting comfort and
#   familiarity rather than avoidance. My job in health care and social services
#   regularly takes me across diverse neighborhoods, so the effect is mild.

cbg_preferences = {
    'income': {'High': 0.85, 'Medium': 1.05, 'Low': 1.1},
    'race': {'White': 0.9, 'Black': 1.2, 'Other': 1.0}
}
```

### Exploration and return

```python
# Exploration probabilities based on visited count (S)
# S=1-4, S=5-9, S=10-14, S=15-19, S=20-24, S>=25
# As an older woman (60+) still working in health care/social assistance, my week is
# anchored by a few core places: my workplace (clinic/care facility), my church/community
# center, a nearby grocery store, and medical appointments. Early in the week I go to some
# new venues (pharmacy, a different store, visiting family), but I keep coming back to the
# same core spots. My routine is fairly settled, so exploration declines steadily as my set
# of visited places grows. I still try some new places later in the week (errands, a
# different clinic or a community event), so the probability never drops to zero.
exploration_probs = [0.55, 0.42, 0.32, 0.25, 0.20, 0.16]

# Being over 60 and living in a low-income neighborhood, I likely rely on walking, buses,
# or rides from others rather than a car. Long trips are tiring and costly in time and money,
# so distance strongly discourages me from visiting faraway places. I prefer venues close to
# home or along my usual route to work.
alpha_multiplier = 1.5
```

## T25

`NYC_1963` · Low home-CBG income · Other · Under 18 years

### POI-category preferences

```python
# Profile: male teenager (under 18) living in a low-income, low-education neighborhood,
# working a part-time job in retail trade.

# 0: Wholesale & Retail Trade, Transportation and Warehousing
#    I work in retail, so I visit these places regularly for my shifts.
#    As a teen I also hang out at stores and use transit to get around. High interest.
# 1: Others
#    Miscellaneous places (religious sites, services, errands with family). Moderate.
# 2: Educational Services
#    Being under 18, school is still my main daily anchor. Very high.
# 3: Health Care and Social Assistance
#    Young and generally healthy, so only occasional checkups.
#    Community or social-assistance programs may matter a bit in a low-income area. Low.
# 4: Arts, Entertainment, and Recreation
#    Teens love parks, sports courts, gaming spots and movies.
#    Cheap or free recreation is appealing. High.
# 5: Accommodation and Food Services
#    Fast food and cheap eats with friends after school or work. Fairly high,
#    limited somewhat by budget.

scores = [0.75, 0.35, 0.9, 0.15, 0.7, 0.6]
```

### Neighborhood affinity

```python
# Profile: male teenager (under 18) working part-time in retail, living in a
# low-income, low-education neighborhood.
#
# Income logic:
# - As a teen with limited money and usually no car, I mostly go where it's
#   familiar, affordable and reachable by walking, bike or transit. That favors
#   low- and medium-income areas, which look like my own neighborhood.
# - Medium-income areas often have malls, fast food, movie theaters and
#   recreation spots that teens like. They also have retail jobs like mine.
#   So they get a slight boost.
# - High-income areas can feel less welcoming and are often harder to reach.
#   But teens still visit them for shopping centers and entertainment, so the
#   penalty is only mild.
#
# Race logic:
# - Familiarity and existing social ties (friends, family, community) give a
#   small boost to places where many residents share my background ('Other').
# - The effect is modest. Teens in school and retail jobs mix across groups,
#   so the other categories stay close to neutral (1.0).
cbg_preferences = {
    'income': {
        'High': 0.85,    # less affordable, harder to reach, can feel unfamiliar
        'Medium': 1.1,   # malls, entertainment and food spots popular with teens
        'Low': 1.15      # familiar, close to home, affordable
    },
    'race': {
        'White': 0.95,   # nearly neutral
        'Black': 1.0,    # neutral
        'Other': 1.1     # slight familiarity and community-tie preference
    }
}
```

### Exploration and return

```python
# Exploration probabilities based on visited count (S)
# S=1-4, S=5-9, S=10-14, S=15-19, S=20-24, S>=25
# As a teenager under 18 working part-time in retail, my week is anchored by a few
# core places: home-area stores, school, and my retail job. Early in the week I keep
# bouncing between these, so early exploration is high but not extreme.
# Teens do like hanging out at new spots with friends (food places, malls, parks),
# so exploration declines gradually rather than collapsing. My limited money and
# mobility in a low-income area keep my set of distinct venues modest, so the later
# values stay lower but still noticeable.
exploration_probs = [0.68, 0.50, 0.38, 0.30, 0.24, 0.20]

# Under 18 means I likely can't drive and rely on walking, biking, transit, or rides.
# Living in a low-income neighborhood also means less money for travel. So distance
# deters me more than it does a typical resident, and I mostly stick to nearby venues.
alpha_multiplier = 1.4
```

## T26

`NYC_0218` · Low home-CBG income · Other · 18 to 60 years

### POI-category preferences

```python
# As a working-age woman (18-60) employed in transportation, warehousing and utilities,
# my daily mobility is strongly tied to work sites and retail/logistics hubs.
# Living in a lower-income but well-educated neighborhood means I am budget-conscious
# but still value learning and practical services.

scores = [
    0.85,  # 0: Wholesale & Retail Trade, Transportation and Warehousing - my workplace sector
           #    (depots, warehouses, transit hubs) plus regular errands for groceries and essentials.
    0.50,  # 1: Others - miscellaneous services (banks, repairs, government offices) visited occasionally.
    0.30,  # 2: Educational Services - moderate interest. My high-education neighborhood suggests
           #    some value on training or courses, possibly for career advancement or for kids.
    0.45,  # 3: Health Care and Social Assistance - routine checkups, and physically demanding work
           #    may require clinic visits. Social assistance is useful on a lower-income budget.
    0.35,  # 4: Arts, Entertainment, and Recreation - occasional leisure (parks, fitness),
           #    limited by shift-work schedules and budget.
    0.55,  # 5: Accommodation and Food Services - affordable quick meals and coffee during long
           #    or irregular shifts, plus occasional social dining.
]
```

### Neighborhood affinity

```python
# Profile: working-age woman in transportation/warehousing/utilities, living in a
# low-income but highly educated neighborhood, racial group "Other".
#
# Income logic:
# - My own neighborhood is low-income, so low-income areas feel familiar and
#   affordable. Many logistics and warehousing sites and shift-work errands sit in
#   working-class or mixed areas, so I lean slightly toward Low and Medium.
# - High-income areas are a little less attractive. Prices tend to be higher
#   there, and my job rarely takes me there. The effect is mild, not avoidance.
# - Medium-income areas are a comfortable middle ground, often with good value
#   and amenities.
#
# Race logic:
# - I may feel slightly more at ease in places with people who share my
#   background, so "Other" gets a modest boost.
# - Otherwise, racial composition has little effect on where I go. White and
#   Black areas stay close to neutral.
cbg_preferences = {
    'income': {'High': 0.9, 'Medium': 1.1, 'Low': 1.1},
    'race': {'White': 1.0, 'Black': 1.0, 'Other': 1.1}
}
```

### Exploration and return

```python
# Exploration probabilities based on visited count (S)
# S=1-4, S=5-9, S=10-14, S=15-19, S=20-24, S>=25
# As a working-age woman in transportation/warehousing, my week is anchored by a few
# core places: work (possibly shift-based), home-area grocery store, and errands.
# Early in the week I still try new venues fairly often, but I also return to work and
# my local stores several times, so S=1-4 is high but not near 1.0.
# My job may take me around the city, which exposes me to new stops (gas stations,
# food places, shops), so exploration declines only gradually and stays noticeable.
# With a low-income neighborhood, I lean on familiar, affordable places, so returns
# grow steadily as my set of visited places expands.
exploration_probs = [0.62, 0.48, 0.38, 0.31, 0.26, 0.22]

# Living in a low-income area, I'm cost- and time-conscious, so travel is a burden for
# discretionary trips. But working in transportation makes me comfortable moving around
# the city and used to longer commutes, which partly offsets that.
# Net result: slightly above-typical distance sensitivity.
alpha_multiplier = 1.1
```

## T27

`NYC_0551` · Low home-CBG income · Other · Over 60 years

### POI-category preferences

```python
# Profile: Female, over 60, working in public administration, living in a
# low-income but highly educated neighborhood.

scores = [
    0.6,   # 0: Retail/Transportation - regular grocery and household shopping,
           #    plus reliance on public transit given the low-income area and age.
    0.55,  # 1: Others - errands to government offices, religious or community
           #    centers, and services tied to my public administration work.
    0.2,   # 2: Educational Services - an educated area suggests some interest in
           #    libraries or lifelong-learning classes, but schools are mostly
           #    irrelevant at my age.
    0.75,  # 3: Health Care & Social Assistance - frequent medical visits,
           #    pharmacies, and senior or social services are a priority after 60.
    0.4,   # 4: Arts/Entertainment/Recreation - moderate interest in parks, walks,
           #    and cultural activities, which fits an educated outlook, limited
           #    by budget and energy.
    0.35,  # 5: Accommodation & Food - occasional affordable meals or coffee with
           #    friends, kept modest by a low-income budget.
]
```

### Neighborhood affinity

```python
# Profile: Female, over 60, race "Other", works in public administration.
# I live in a low-income but highly educated neighborhood.
#
# Income logic:
# - I am used to low-income areas, and familiarity matters to older residents.
#   Familiar, nearby places feel comfortable, so Low gets a mild boost.
# - Medium-income areas are a comfortable middle ground. They often have
#   stable services like clinics, pharmacies and community centers.
# - High-income areas are not off-putting, but they can feel less familiar
#   or more expensive. My public-sector job and fixed retirement-age budget
#   make me price-conscious, so High stays near neutral.
#
# Race logic:
# - I have a mild preference for neighborhoods where people share my
#   background ("Other"), for cultural familiarity and community ties.
# - Working in public administration, I deal with diverse residents, so
#   I am fairly open to all neighborhoods. Other groups stay close to neutral.
cbg_preferences = {
    'income': {'High': 0.95, 'Medium': 1.1, 'Low': 1.1},
    'race': {'White': 0.95, 'Black': 0.95, 'Other': 1.15}
}
```

### Exploration and return

```python
# Exploration probabilities based on visited count (S)
# S=1-4, S=5-9, S=10-14, S=15-19, S=20-24, S>=25
# As a woman over 60 still working in public administration, my week is fairly routine:
# home, office, a nearby grocery store, a clinic or pharmacy, and perhaps a regular cafe.
# Early in the week I return several times to these core places, so even at small S
# my chance of exploring is moderate rather than very high.
# As my set of visited places grows, I mostly cycle among familiar venues.
# I still try some new places now and then, such as a different shop, a medical
# appointment, or a community or cultural event, so the decline is gradual.
# Over about 50 visits I would likely reach roughly 15-20 distinct places.
exploration_probs = [0.55, 0.40, 0.30, 0.24, 0.19, 0.15]

# Being older, I prefer shorter trips and close-by services, and walking or transit
# takes more effort for me. A low-income neighbourhood may also mean less car access.
# My commute to a public-sector job keeps me somewhat mobile, so distance matters
# more than for a typical resident, but not drastically more.
alpha_multiplier = 1.3
```
