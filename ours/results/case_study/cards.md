# Case cards: which explanation makes more sense?

Each case shows a real user and two ways to change their history so that the recommender puts a chosen movie at #1. The two explanations come from different methods, in random order.

Fill in `annotation_items.csv` (plausibility of each inserted movie, 1-5) and `annotation_cases.csv` (relevance, simplicity, overall: A, B or tie). Do not open `key.csv` until everyone has finished.

**Plausibility, 1-5:** given this user's movies, how likely is it that they watched the inserted movie? 1 = clearly out of character, 3 = could go either way, 5 = fits perfectly. If the same movie is inserted twice, rate each line; nobody rates a movie twice in this data.

**Note on the goal:** the target movie was picked at random from the user's top 50, so it can be an odd choice for this user. Judge the explanations for the goal as given, not the goal itself.

**Relevance:** which explanation makes more sense as a reason to recommend the target movie?

**Simplicity:** which explanation is easier to understand?

**Overall:** which explanation would you rather show to this user?

---

## Case C01

**This user's 15 most recent movies** (newest first, 100 in the history the model sees):

1. Junior (1994) [Comedy, Sci-Fi]
2. L.A. Confidential (1997) [Crime, Film-Noir, Mystery, Thriller]
3. Man Who Knew Too Little, The (1997) [Comedy, Mystery]
4. G.I. Jane (1997) [Action, Drama, War]
5. Austin Powers: International Man of Mystery (1997) [Comedy]
6. Fallen (1998) [Action, Mystery, Thriller]
7. I Know What You Did Last Summer (1997) [Horror, Mystery, Thriller]
8. Game, The (1997) [Mystery, Thriller]
9. Eye for an Eye (1996) [Drama, Thriller]
10. Congo (1995) [Action, Adventure, Mystery, Sci-Fi]
11. Relic, The (1997) [Horror]
12. Island of Dr. Moreau, The (1996) [Sci-Fi, Thriller]
13. Jaws 2 (1978) [Action, Horror]
14. Star Trek V: The Final Frontier (1989) [Action, Adventure, Sci-Fi]
15. Sliver (1993) [Thriller]

**Overall taste:** Action 20%, Thriller 19%, Drama 10%, Adventure 9%, Comedy 9%

**Goal:** the recommender's current #1 is "Titanic (1997) [Action, Drama, Romance]". Make it recommend "Home Alone (1990) [Children's, Comedy]" as #1 instead (it is now at #32).

**Explanation A:** had this user watched differently:
- replace "Metro (1997) [Action]" (watched 98 movies ago) with "Addams Family Values (1993) [Comedy]"
- replace "Silence of the Lambs, The (1991) [Drama, Thriller]" (watched 52 movies ago) with "Free Willy (1993) [Adventure, Children's, Drama]"
- replace "Junior (1994) [Comedy, Sci-Fi]" (the most recent movie) with "Santa Clause, The (1994) [Children's, Comedy]"

**Explanation B:** had this user watched differently:
- replace "Silence of the Lambs, The (1991) [Drama, Thriller]" (watched 52 movies ago) with "Big Blue, The (Grand bleu, Le) (1988) [Adventure, Romance]"
- replace "Junior (1994) [Comedy, Sci-Fi]" (the most recent movie) with "Horseman on the Roof, The (Hussard sur le toit, Le) (1995) [Drama]"


---

## Case C02

**This user's 15 most recent movies** (newest first, 25 in the history the model sees):

1. Fifth Element, The (1997) [Action, Sci-Fi]
2. Jerry Maguire (1996) [Drama, Romance]
3. Mystery Science Theater 3000: The Movie (1996) [Comedy, Sci-Fi]
4. Time to Kill, A (1996) [Drama]
5. Broken Arrow (1996) [Action, Thriller]
6. Private Parts (1997) [Comedy, Drama]
7. Rock, The (1996) [Action, Adventure, Thriller]
8. Tin Cup (1996) [Comedy, Romance]
9. Fargo (1996) [Crime, Drama, Thriller]
10. Trainspotting (1996) [Drama]
11. Twelve Monkeys (1995) [Drama, Sci-Fi]
12. Primal Fear (1996) [Drama, Thriller]
13. Lone Star (1996) [Drama, Mystery]
14. Mr. Holland's Opus (1995) [Drama]
15. People vs. Larry Flynt, The (1996) [Drama]

**Overall taste:** Drama 24%, Comedy 13%, Action 13%, Sci-Fi 11%, Romance 9%

**Goal:** the recommender's current #1 is "Independence Day (ID4) (1996) [Action, Sci-Fi, War]". Make it recommend "Leaving Las Vegas (1995) [Drama, Romance]" as #1 instead (it is now at #29).

**Explanation A:** had this user watched differently:
- replace "Contact (1997) [Drama, Sci-Fi]" (watched 25 movies ago) with "Lawrence of Arabia (1962) [Adventure, War]"
- replace "Fifth Element, The (1997) [Action, Sci-Fi]" (the most recent movie) with "Safe (1995) [Thriller]"

**Explanation B:** had this user watched differently:
- replace "Private Parts (1997) [Comedy, Drama]" (watched 6 movies ago) with "Secrets & Lies (1996) [Drama]"
- replace "Fifth Element, The (1997) [Action, Sci-Fi]" (the most recent movie) with "Dead Man Walking (1995) [Drama]"


---

## Case C03

**This user's 15 most recent movies** (newest first, 35 in the history the model sees):

1. Lost Highway (1997) [Mystery]
2. Trainspotting (1996) [Drama]
3. George of the Jungle (1997) [Children's, Comedy]
4. Dead Man Walking (1995) [Drama]
5. Men in Black (1997) [Action, Adventure, Comedy, Sci-Fi]
6. My Best Friend's Wedding (1997) [Comedy, Romance]
7. Return of the Jedi (1983) [Action, Adventure, Romance, Sci-Fi, War]
8. Star Wars (1977) [Action, Adventure, Romance, Sci-Fi, War]
9. Leaving Las Vegas (1995) [Drama, Romance]
10. Back to the Future (1985) [Comedy, Sci-Fi]
11. Young Frankenstein (1974) [Comedy, Horror]
12. Muriel's Wedding (1994) [Comedy, Romance]
13. Pulp Fiction (1994) [Crime, Drama]
14. Indiana Jones and the Last Crusade (1989) [Action, Adventure]
15. Annie Hall (1977) [Comedy, Romance]

**Overall taste:** Drama 21%, Comedy 17%, Romance 17%, Action 9%, Sci-Fi 8%

**Goal:** the recommender's current #1 is "Scream (1996) [Horror, Thriller]". Make it recommend "Independence Day (ID4) (1996) [Action, Sci-Fi, War]" as #1 instead (it is now at #2).

**Explanation A:** had this user watched differently:
- replace "One Fine Day (1996) [Drama, Romance]" (watched 21 movies ago) with "Twelfth Night (1996) [Comedy, Drama, Romance]"

**Explanation B:** had this user watched differently:
- replace "Volcano (1997) [Drama, Thriller]" (watched 34 movies ago) with "Pompatus of Love, The (1996) [Comedy, Drama]"


---

## Case C04

**This user's 15 most recent movies** (newest first, 24 in the history the model sees):

1. Searching for Bobby Fischer (1993) [Drama]
2. Philadelphia (1993) [Drama]
3. E.T. the Extra-Terrestrial (1982) [Children's, Drama, Fantasy, Sci-Fi]
4. Clockwork Orange, A (1971) [Sci-Fi]
5. Apocalypse Now (1979) [Drama, War]
6. Killing Fields, The (1984) [Drama, War]
7. Crying Game, The (1992) [Action, Drama, Romance, War]
8. Adventures of Priscilla, Queen of the Desert, The (1994) [Comedy, Drama]
9. Schindler's List (1993) [Drama, War]
10. Gandhi (1982) [Drama]
11. Garden of Finzi-Contini, The (Giardino dei Finzi-Contini, Il) (1970) [Drama]
12. Bridge on the River Kwai, The (1957) [Drama, War]
13. Remains of the Day, The (1993) [Drama]
14. Amadeus (1984) [Drama, Mystery]
15. Paris Is Burning (1990) [Documentary]

**Overall taste:** Drama 47%, War 16%, Romance 11%, Action 7%, Comedy 4%

**Goal:** the recommender's current #1 is "2001: A Space Odyssey (1968) [Drama, Mystery, Sci-Fi, Thriller]". Make it recommend "Silence of the Lambs, The (1991) [Drama, Thriller]" as #1 instead (it is now at #36).

**Explanation A:** had this user watched differently:
- replace "Searching for Bobby Fischer (1993) [Drama]" (the most recent movie) with "Last Dance (1996) [Drama]"

**Explanation B:** had this user watched differently:
- replace "Searching for Bobby Fischer (1993) [Drama]" (the most recent movie) with "Psycho (1960) [Horror, Romance, Thriller]"


---

## Case C05

**This user's 15 most recent movies** (newest first, 34 in the history the model sees):

1. Face/Off (1997) [Action, Sci-Fi, Thriller]
2. Heat (1995) [Action, Crime, Thriller]
3. Star Trek: First Contact (1996) [Action, Adventure, Sci-Fi]
4. Fargo (1996) [Crime, Drama, Thriller]
5. Return of the Jedi (1983) [Action, Adventure, Romance, Sci-Fi, War]
6. Close Shave, A (1995) [Animation, Comedy, Thriller]
7. Ulee's Gold (1997) [Drama]
8. Ridicule (1996) [Drama]
9. Michael Collins (1996) [Drama, War]
10. Leaving Las Vegas (1995) [Drama, Romance]
11. Mr. Holland's Opus (1995) [Drama]
12. Bean (1997) [Comedy]
13. Murder at 1600 (1997) [Mystery, Thriller]
14. Scream (1996) [Horror, Thriller]
15. Mother (1996) [Comedy]

**Overall taste:** Drama 22%, Thriller 15%, Action 11%, Comedy 11%, Romance 8%

**Goal:** the recommender's current #1 is "Men in Black (1997) [Action, Adventure, Comedy, Sci-Fi]". Make it recommend "Dead Man Walking (1995) [Drama]" as #1 instead (it is now at #9).

**Explanation A:** had this user watched differently:
- replace "Face/Off (1997) [Action, Sci-Fi, Thriller]" (the most recent movie) with "Lone Star (1996) [Drama, Mystery]"

**Explanation B:** had this user watched differently:
- replace "Ridicule (1996) [Drama]" (watched 8 movies ago) with "Sting, The (1973) [Comedy, Crime]"
- replace "Close Shave, A (1995) [Animation, Comedy, Thriller]" (watched 6 movies ago) with "Spice World (1997) [Comedy, Musical]"
- replace "Face/Off (1997) [Action, Sci-Fi, Thriller]" (the most recent movie) with "Shanghai Triad (Yao a yao yao dao waipo qiao) (1995) [Drama]"


---

## Case C06

**This user's 15 most recent movies** (newest first, 29 in the history the model sees):

1. Anna Karenina (1997) [Drama, Romance]
2. Saint, The (1997) [Action, Romance, Thriller]
3. Volcano (1997) [Drama, Thriller]
4. Devil's Own, The (1997) [Action, Drama, Thriller, War]
5. Scream (1996) [Horror, Thriller]
6. Chasing Amy (1997) [Drama, Romance]
7. Contact (1997) [Drama, Sci-Fi]
8. Kiss Me, Guido (1997) [Comedy]
9. Picture Perfect (1997) [Comedy, Romance]
10. Afterglow (1997) [Drama, Romance]
11. Oscar & Lucinda (1997) [Drama, Romance]
12. Mad City (1997) [Action, Drama]
13. Edge, The (1997) [Adventure, Thriller]
14. Fly Away Home (1996) [Adventure, Children's]
15. Washington Square (1997) [Drama]

**Overall taste:** Drama 29%, Thriller 16%, Romance 14%, Action 8%, Comedy 6%

**Goal:** the recommender's current #1 is "Liar Liar (1997) [Comedy]". Make it recommend "Midnight in the Garden of Good and Evil (1997) [Comedy, Crime, Drama, Mystery]" as #1 instead (it is now at #19).

**Explanation A:** had this user watched differently:
- replace "Anna Karenina (1997) [Drama, Romance]" (the most recent movie) with "Man Who Knew Too Little, The (1997) [Comedy, Mystery]"

**Explanation B:** had this user watched differently:
- replace "Anna Karenina (1997) [Drama, Romance]" (the most recent movie) with "French Kiss (1995) [Comedy, Romance]"


---

## Case C07

**This user's 15 most recent movies** (newest first, 75 in the history the model sees):

1. Wizard of Oz, The (1939) [Adventure, Children's, Drama, Musical]
2. Hunt for Red October, The (1990) [Action, Thriller]
3. Some Like It Hot (1959) [Comedy, Crime]
4. North by Northwest (1959) [Comedy, Thriller]
5. Princess Bride, The (1987) [Action, Adventure, Comedy, Romance]
6. Right Stuff, The (1983) [Drama]
7. Braveheart (1995) [Action, Drama, War]
8. Wallace & Gromit: The Best of Aardman Animation (1996) [Animation]
9. Shawshank Redemption, The (1994) [Drama]
10. Ruby in Paradise (1993) [Drama]
11. Wrong Trousers, The (1993) [Animation, Comedy]
12. Empire Strikes Back, The (1980) [Action, Adventure, Drama, Romance, Sci-Fi, War]
13. Casablanca (1942) [Drama, Romance, War]
14. Raiders of the Lost Ark (1981) [Action, Adventure]
15. Monty Python and the Holy Grail (1974) [Comedy]

**Overall taste:** Action 15%, Drama 15%, Comedy 15%, Thriller 12%, Romance 8%

**Goal:** the recommender's current #1 is "Terminator 2: Judgment Day (1991) [Action, Sci-Fi, Thriller]". Make it recommend "Patton (1970) [Drama, War]" as #1 instead (it is now at #47).

**Explanation A:** had this user watched differently:
- replace "Ruby in Paradise (1993) [Drama]" (watched 10 movies ago) with "His Girl Friday (1940) [Comedy]"
- replace "Wizard of Oz, The (1939) [Adventure, Children's, Drama, Musical]" (the most recent movie) with "Graduate, The (1967) [Drama, Romance]"

**Explanation B:** had this user watched differently:
- replace "People vs. Larry Flynt, The (1996) [Drama]" (watched 32 movies ago) with "Dunston Checks In (1996) [Comedy]"
- replace "Wizard of Oz, The (1939) [Adventure, Children's, Drama, Musical]" (the most recent movie) with "Spellbound (1945) [Mystery, Romance, Thriller]"


---

## Case C08

**This user's 15 most recent movies** (newest first, 21 in the history the model sees):

1. Butch Cassidy and the Sundance Kid (1969) [Action, Comedy, Western]
2. Indiana Jones and the Last Crusade (1989) [Action, Adventure]
3. Pretty Woman (1990) [Comedy, Romance]
4. Hunt for Red October, The (1990) [Action, Thriller]
5. Dante's Peak (1997) [Action, Thriller]
6. Dragonheart (1996) [Action, Adventure, Fantasy]
7. Independence Day (ID4) (1996) [Action, Sci-Fi, War]
8. Glimmer Man, The (1996) [Action, Thriller]
9. Executive Decision (1996) [Action, Thriller]
10. Broken Arrow (1996) [Action, Thriller]
11. Twister (1996) [Action, Adventure, Thriller]
12. Mission: Impossible (1996) [Action, Adventure, Mystery]
13. Men in Black (1997) [Action, Adventure, Comedy, Sci-Fi]
14. Star Trek: First Contact (1996) [Action, Adventure, Sci-Fi]
15. Rock, The (1996) [Action, Adventure, Thriller]

**Overall taste:** Action 32%, Adventure 16%, Sci-Fi 12%, Thriller 12%, Comedy 7%

**Goal:** the recommender's current #1 is "Raiders of the Lost Ark (1981) [Action, Adventure]". Make it recommend "Jurassic Park (1993) [Action, Adventure, Sci-Fi]" as #1 instead (it is now at #6).

**Explanation A:** had this user watched differently:
- replace "Contact (1997) [Drama, Sci-Fi]" (watched 20 movies ago) with "Dangerous Minds (1995) [Drama]"

**Explanation B:** had this user watched differently:
- replace "Butch Cassidy and the Sundance Kid (1969) [Action, Comedy, Western]" (the most recent movie) with "True Lies (1994) [Action, Adventure, Comedy, Romance]"


---

## Case C09

**This user's 15 most recent movies** (newest first, 38 in the history the model sees):

1. Juror, The (1996) [Drama, Thriller]
2. Glimmer Man, The (1996) [Action, Thriller]
3. Father of the Bride Part II (1995) [Comedy]
4. Vegas Vacation (1997) [Comedy]
5. Cable Guy, The (1996) [Comedy]
6. Get on the Bus (1996) [Drama]
7. Mission: Impossible (1996) [Action, Adventure, Mystery]
8. English Patient, The (1996) [Drama, Romance, War]
9. Liar Liar (1997) [Comedy]
10. First Wives Club, The (1996) [Comedy]
11. Marvin's Room (1996) [Drama]
12. Mars Attacks! (1996) [Action, Comedy, Sci-Fi, War]
13. Kingpin (1996) [Comedy]
14. Dragonheart (1996) [Action, Adventure, Fantasy]
15. Independence Day (ID4) (1996) [Action, Sci-Fi, War]

**Overall taste:** Drama 25%, Comedy 16%, Action 13%, Thriller 12%, Romance 9%

**Goal:** the recommender's current #1 is "Nutty Professor, The (1996) [Comedy, Fantasy, Romance, Sci-Fi]". Make it recommend "Thinner (1996) [Horror, Thriller]" as #1 instead (it is now at #27).

**Explanation A:** had this user watched differently:
- replace "My Best Friend's Wedding (1997) [Comedy, Romance]" (watched 28 movies ago) with "Juror, The (1996) [Drama, Thriller]"
- replace "Once Upon a Time... When We Were Colored (1995) [Drama]" (watched 22 movies ago) with "Mr. Wrong (1996) [Comedy]"
- replace "Get on the Bus (1996) [Drama]" (watched 6 movies ago) with "Switchblade Sisters (1975) [Crime]"
- replace "Glimmer Man, The (1996) [Action, Thriller]" (watched 2 movies ago) with "Bio-Dome (1996) [Comedy]"
- replace "Juror, The (1996) [Drama, Thriller]" (the most recent movie) with "Fled (1996) [Action, Adventure]"

**Explanation B:** had this user watched differently:
- replace "Dragonheart (1996) [Action, Adventure, Fantasy]" (watched 14 movies ago) with "Blood Beach (1981) [Action, Horror]"
- replace "Juror, The (1996) [Drama, Thriller]" (the most recent movie) with "Halloween: The Curse of Michael Myers (1995) [Horror, Thriller]"


---

## Case C10

**This user's 15 most recent movies** (newest first, 92 in the history the model sees):

1. Face/Off (1997) [Action, Sci-Fi, Thriller]
2. Fifth Element, The (1997) [Action, Sci-Fi]
3. Chasing Amy (1997) [Drama, Romance]
4. Star Wars (1977) [Action, Adventure, Romance, Sci-Fi, War]
5. Donnie Brasco (1997) [Crime, Drama]
6. Sleepers (1996) [Crime, Drama]
7. 2 Days in the Valley (1996) [Crime]
8. Multiplicity (1996) [Comedy]
9. Ghost and the Darkness, The (1996) [Action, Adventure]
10. Kansas City (1996) [Crime]
11. Escape from L.A. (1996) [Action, Adventure, Sci-Fi, Thriller]
12. River Wild, The (1994) [Action, Thriller]
13. Broken Arrow (1996) [Action, Thriller]
14. Michael (1996) [Comedy, Romance]
15. Diabolique (1996) [Drama, Thriller]

**Overall taste:** Drama 20%, Action 16%, Thriller 15%, Romance 9%, Comedy 8%

**Goal:** the recommender's current #1 is "Romy and Michele's High School Reunion (1997) [Comedy]". Make it recommend "Men in Black (1997) [Action, Adventure, Comedy, Sci-Fi]" as #1 instead (it is now at #4).

**Explanation A:** had this user watched differently:
- replace "L.A. Confidential (1997) [Crime, Film-Noir, Mystery, Thriller]" (watched 92 movies ago) with "Paper, The (1994) [Comedy, Drama]"
- replace "Boogie Nights (1997) [Drama]" (watched 91 movies ago) with "Robin Hood: Men in Tights (1993) [Comedy]"
- replace "One Night Stand (1997) [Drama]" (watched 62 movies ago) with "Paper, The (1994) [Comedy, Drama]"
- replace "Grass Harp, The (1995) [Drama]" (watched 24 movies ago) with "Cats Don't Dance (1997) [Animation, Children's, Musical]"

**Explanation B:** had this user watched differently:
- replace "Fear (1996) [Thriller]" (watched 20 movies ago) with "My Best Friend's Wedding (1997) [Comedy, Romance]"
- replace "Face/Off (1997) [Action, Sci-Fi, Thriller]" (the most recent movie) with "Return of the Jedi (1983) [Action, Adventure, Romance, Sci-Fi, War]"


---

## Case C11

**This user's 15 most recent movies** (newest first, 100 in the history the model sees):

1. Alice in Wonderland (1951) [Animation, Children's, Musical]
2. That Darn Cat! (1965) [Children's, Comedy, Mystery]
3. Wyatt Earp (1994) [Western]
4. Lawrence of Arabia (1962) [Adventure, War]
5. Mission: Impossible (1996) [Action, Adventure, Mystery]
6. Tin Cup (1996) [Comedy, Romance]
7. Aladdin and the King of Thieves (1996) [Animation, Children's, Comedy]
8. Bedknobs and Broomsticks (1971) [Adventure, Children's, Musical]
9. Pretty Woman (1990) [Comedy, Romance]
10. Casino (1995) [Drama]
11. Pink Floyd - The Wall (1982) [Drama, Musical, War]
12. Leaving Las Vegas (1995) [Drama, Romance]
13. Cape Fear (1962) [Film-Noir, Thriller]
14. Richard III (1995) [Drama, War]
15. Under Siege (1992) [Action]

**Overall taste:** Drama 15%, Action 11%, Comedy 11%, Romance 10%, Adventure 8%

**Goal:** the recommender's current #1 is "Aristocats, The (1970) [Animation, Children's]". Make it recommend "Willy Wonka and the Chocolate Factory (1971) [Adventure, Children's, Comedy]" as #1 instead (it is now at #2).

**Explanation A:** had this user watched differently:
- replace "Maltese Falcon, The (1941) [Film-Noir, Mystery]" (watched 77 movies ago) with "Nénette et Boni (1996) [Drama]"

**Explanation B:** had this user watched differently:
- replace "Richard III (1995) [Drama, War]" (watched 14 movies ago) with "Mighty Aphrodite (1995) [Comedy]"


---

## Case C12

**This user's 15 most recent movies** (newest first, 100 in the history the model sees):

1. Alien (1979) [Action, Horror, Sci-Fi, Thriller]
2. Groundhog Day (1993) [Comedy, Romance]
3. Postino, Il (1994) [Drama, Romance]
4. Hearts and Minds (1996) [Drama]
5. Seven (Se7en) (1995) [Crime, Thriller]
6. Unforgiven (1992) [Western]
7. Walkabout (1971) [Drama]
8. Usual Suspects, The (1995) [Crime, Thriller]
9. Cinema Paradiso (1988) [Comedy, Drama, Romance]
10. Taxi Driver (1976) [Drama, Thriller]
11. Cold Comfort Farm (1995) [Comedy]
12. Day the Earth Stood Still, The (1951) [Drama, Sci-Fi]
13. Terminator 2: Judgment Day (1991) [Action, Sci-Fi, Thriller]
14. Antonia's Line (1995) [Drama]
15. Pulp Fiction (1994) [Crime, Drama]

**Overall taste:** Drama 27%, Comedy 11%, Thriller 9%, Romance 9%, Action 8%

**Goal:** the recommender's current #1 is "Crumb (1994) [Documentary]". Make it recommend "Breaking the Waves (1996) [Drama]" as #1 instead (it is now at #12).

**Explanation A:** had this user watched differently:
- replace "Alien (1979) [Action, Horror, Sci-Fi, Thriller]" (the most recent movie) with "Manny & Lo (1996) [Drama]"

**Explanation B:** had this user watched differently:
- replace "Twelve Monkeys (1995) [Drama, Sci-Fi]" (watched 65 movies ago) with "Candyman: Farewell to the Flesh (1995) [Horror]"
- replace "In the Name of the Father (1993) [Drama]" (watched 36 movies ago) with "Candyman: Farewell to the Flesh (1995) [Horror]"


---

## Case C13

**This user's 15 most recent movies** (newest first, 19 in the history the model sees):

1. Diabolique (1996) [Drama, Thriller]
2. Twister (1996) [Action, Adventure, Thriller]
3. Screamers (1995) [Sci-Fi]
4. Jane Eyre (1996) [Drama, Romance]
5. Birdcage, The (1996) [Comedy]
6. Mr. Holland's Opus (1995) [Drama]
7. Independence Day (ID4) (1996) [Action, Sci-Fi, War]
8. Hunchback of Notre Dame, The (1996) [Animation, Children's, Musical]
9. Star Trek: First Contact (1996) [Action, Adventure, Sci-Fi]
10. Richard III (1995) [Drama, War]
11. Emma (1996) [Drama, Romance]
12. Celluloid Closet, The (1995) [Documentary]
13. Sense and Sensibility (1995) [Drama, Romance]
14. Toy Story (1995) [Animation, Children's, Comedy]
15. Fargo (1996) [Crime, Drama, Thriller]

**Overall taste:** Drama 28%, Sci-Fi 10%, Action 10%, Romance 10%, Thriller 8%

**Goal:** the recommender's current #1 is "Mission: Impossible (1996) [Action, Adventure, Mystery]". Make it recommend "Mars Attacks! (1996) [Action, Comedy, Sci-Fi, War]" as #1 instead (it is now at #6).

**Explanation A:** had this user watched differently:
- replace "Titanic (1997) [Action, Drama, Romance]" (watched 18 movies ago) with "Midnight Dancers (Sibak) (1994) [Comedy, Drama]"
- replace "Good Will Hunting (1997) [Drama]" (watched 17 movies ago) with "Basic Instinct (1992) [Mystery, Thriller]"

**Explanation B:** had this user watched differently:
- replace "Diabolique (1996) [Drama, Thriller]" (the most recent movie) with "Grumpier Old Men (1995) [Comedy, Romance]"


---

## Case C14

**This user's 15 most recent movies** (newest first, 100 in the history the model sees):

1. Free Willy 3: The Rescue (1997) [Adventure, Children's, Drama]
2. Beverly Hills Cop III (1994) [Action, Comedy]
3. Jaws 3-D (1983) [Action, Horror]
4. Rumble in the Bronx (1995) [Action, Adventure, Crime]
5. Kingpin (1996) [Comedy]
6. To Wong Foo, Thanks for Everything! Julie Newmar (1995) [Comedy]
7. Houseguest (1994) [Comedy]
8. Radioland Murders (1994) [Comedy, Mystery, Romance]
9. Return of the Pink Panther, The (1974) [Comedy]
10. Sting, The (1973) [Comedy, Crime]
11. Jack (1996) [Comedy, Drama]
12. Home Alone (1990) [Children's, Comedy]
13. Little Rascals, The (1994) [Children's, Comedy]
14. Santa Clause, The (1994) [Children's, Comedy]
15. Heavyweights (1994) [Children's, Comedy]

**Overall taste:** Comedy 21%, Children's 12%, Drama 12%, Horror 10%, Action 7%

**Goal:** the recommender's current #1 is "That Darn Cat! (1997) [Children's, Comedy, Mystery]". Make it recommend "Richie Rich (1994) [Children's, Comedy]" as #1 instead (it is now at #9).

**Explanation A:** had this user watched differently:
- replace "Free Willy 3: The Rescue (1997) [Adventure, Children's, Drama]" (the most recent movie) with "Bread and Chocolate (Pane e cioccolata) (1973) [Drama]"

**Explanation B:** had this user watched differently:
- replace "Free Willy 3: The Rescue (1997) [Adventure, Children's, Drama]" (the most recent movie) with "Beverly Hillbillies, The (1993) [Comedy]"


---

## Case C15

**This user's 15 most recent movies** (newest first, 41 in the history the model sees):

1. Jaws (1975) [Action, Horror]
2. Twelve Monkeys (1995) [Drama, Sci-Fi]
3. Remains of the Day, The (1993) [Drama]
4. Silence of the Lambs, The (1991) [Drama, Thriller]
5. Touch of Evil (1958) [Crime, Film-Noir, Thriller]
6. Reservoir Dogs (1992) [Crime, Thriller]
7. Usual Suspects, The (1995) [Crime, Thriller]
8. Bound (1996) [Crime, Drama, Romance, Thriller]
9. Fargo (1996) [Crime, Drama, Thriller]
10. Manchurian Candidate, The (1962) [Film-Noir, Thriller]
11. When Harry Met Sally... (1989) [Comedy, Romance]
12. Sting, The (1973) [Comedy, Crime]
13. American President, The (1995) [Comedy, Drama, Romance]
14. Princess Bride, The (1987) [Action, Adventure, Comedy, Romance]
15. Real Genius (1985) [Comedy]

**Overall taste:** Action 19%, Thriller 15%, Crime 12%, Sci-Fi 10%, Romance 9%

**Goal:** the recommender's current #1 is "Abyss, The (1989) [Action, Adventure, Sci-Fi, Thriller]". Make it recommend "Psycho (1960) [Horror, Romance, Thriller]" as #1 instead (it is now at #3).

**Explanation A:** had this user watched differently:
- replace "L.A. Confidential (1997) [Crime, Film-Noir, Mystery, Thriller]" (watched 41 movies ago) with "Victor/Victoria (1982) [Comedy, Musical]"

**Explanation B:** had this user watched differently:
- replace "L.A. Confidential (1997) [Crime, Film-Noir, Mystery, Thriller]" (watched 41 movies ago) with "Naked Gun 33 1/3: The Final Insult (1994) [Comedy]"


---

## Case C16

**This user's 15 most recent movies** (newest first, 100 in the history the model sees):

1. To Live (Huozhe) (1994) [Drama]
2. Perez Family, The (1995) [Comedy, Romance]
3. How to Make an American Quilt (1995) [Drama, Romance]
4. Up Close and Personal (1996) [Drama, Romance]
5. Pretty Woman (1990) [Comedy, Romance]
6. Barcelona (1994) [Comedy, Romance]
7. While You Were Sleeping (1995) [Comedy, Romance]
8. Walk in the Clouds, A (1995) [Drama, Romance]
9. Home for the Holidays (1995) [Drama, Romance]
10. Speechless (1994) [Comedy, Romance]
11. Bullets Over Broadway (1994) [Comedy]
12. Fish Called Wanda, A (1988) [Comedy]
13. Back to the Future (1985) [Comedy, Sci-Fi]
14. My Favorite Year (1982) [Comedy]
15. Local Hero (1983) [Comedy]

**Overall taste:** Drama 31%, Romance 26%, Comedy 23%, Thriller 4%, Adventure 3%

**Goal:** the recommender's current #1 is "Before Sunrise (1995) [Drama, Romance]". Make it recommend "Good Will Hunting (1997) [Drama]" as #1 instead (it is now at #37).

**Explanation A:** had this user watched differently:
- replace "To Live (Huozhe) (1994) [Drama]" (the most recent movie) with "Apt Pupil (1998) [Drama, Thriller]"

**Explanation B:** had this user watched differently:
- replace "To Live (Huozhe) (1994) [Drama]" (the most recent movie) with "Ma vie en rose (My Life in Pink) (1997) [Comedy, Drama]"


---

## Case C17

**This user's 15 most recent movies** (newest first, 40 in the history the model sees):

1. Looking for Richard (1996) [Documentary, Drama]
2. Fargo (1996) [Crime, Drama, Thriller]
3. Trainspotting (1996) [Drama]
4. Surviving Picasso (1996) [Drama]
5. Very Brady Sequel, A (1996) [Comedy]
6. Striptease (1996) [Comedy, Crime]
7. Diabolique (1996) [Drama, Thriller]
8. Twister (1996) [Action, Adventure, Thriller]
9. Mary Reilly (1996) [Drama, Thriller]
10. Sgt. Bilko (1996) [Comedy]
11. Nutty Professor, The (1996) [Comedy, Fantasy, Romance, Sci-Fi]
12. Broken Arrow (1996) [Action, Thriller]
13. Grumpier Old Men (1995) [Comedy, Romance]
14. Tin Cup (1996) [Comedy, Romance]
15. Mulholland Falls (1996) [Crime, Film-Noir, Thriller]

**Overall taste:** Drama 33%, Thriller 15%, Romance 10%, Comedy 10%, War 5%

**Goal:** the recommender's current #1 is "Mars Attacks! (1996) [Action, Comedy, Sci-Fi, War]". Make it recommend "Marvin's Room (1996) [Drama]" as #1 instead (it is now at #9).

**Explanation A:** had this user watched differently:
- replace "Independence Day (ID4) (1996) [Action, Sci-Fi, War]" (watched 30 movies ago) with "What's Love Got to Do with It (1993) [Drama]"

**Explanation B:** had this user watched differently:
- replace "Striptease (1996) [Comedy, Crime]" (watched 6 movies ago) with "Citizen Ruth (1996) [Comedy, Drama]"
- replace "Looking for Richard (1996) [Documentary, Drama]" (the most recent movie) with "Antonia's Line (1995) [Drama]"


---

## Case C18

**This user's 15 most recent movies** (newest first, 100 in the history the model sees):

1. Pinocchio (1940) [Animation, Children's]
2. Aladdin (1992) [Animation, Children's, Comedy, Musical]
3. Weekend at Bernie's (1989) [Comedy]
4. Magnificent Seven, The (1954) [Action, Drama, Western]
5. Star Trek VI: The Undiscovered Country (1991) [Action, Adventure, Sci-Fi]
6. True Lies (1994) [Action, Adventure, Comedy, Romance]
7. Sound of Music, The (1965) [Musical]
8. Nick of Time (1995) [Action, Thriller]
9. Fugitive, The (1993) [Action, Thriller]
10. Apollo 13 (1995) [Action, Drama, Thriller]
11. Renaissance Man (1994) [Comedy, Drama, War]
12. Birds, The (1963) [Horror]
13. Young Frankenstein (1974) [Comedy, Horror]
14. Under Siege (1992) [Action]
15. Dave (1993) [Comedy, Romance]

**Overall taste:** Drama 19%, Comedy 13%, Action 12%, Thriller 10%, Romance 7%

**Goal:** the recommender's current #1 is "Nightmare Before Christmas, The (1993) [Children's, Comedy, Musical]". Make it recommend "Client, The (1994) [Drama, Mystery, Thriller]" as #1 instead (it is now at #27).

**Explanation A:** had this user watched differently:
- replace "Pulp Fiction (1994) [Crime, Drama]" (watched 100 movies ago) with "To Gillian on Her 37th Birthday (1996) [Drama, Romance]"
- replace "Pinocchio (1940) [Animation, Children's]" (the most recent movie) with "Firm, The (1993) [Drama, Thriller]"

**Explanation B:** had this user watched differently:
- replace "Pinocchio (1940) [Animation, Children's]" (the most recent movie) with "Malice (1993) [Thriller]"


---

## Case C19

**This user's 15 most recent movies** (newest first, 20 in the history the model sees):

1. Wrong Trousers, The (1993) [Animation, Comedy]
2. Amadeus (1984) [Drama, Mystery]
3. Back to the Future (1985) [Comedy, Sci-Fi]
4. Pink Floyd - The Wall (1982) [Drama, Musical, War]
5. Highlander (1986) [Action, Adventure]
6. Unbearable Lightness of Being, The (1988) [Drama]
7. Sleepers (1996) [Crime, Drama]
8. Cool Hand Luke (1967) [Comedy, Drama]
9. Bridge on the River Kwai, The (1957) [Drama, War]
10. Dr. Strangelove or: How I Learned to Stop Worrying and Love the Bomb (1963) [Sci-Fi, War]
11. Piano, The (1993) [Drama, Romance]
12. Sting, The (1973) [Comedy, Crime]
13. Fried Green Tomatoes (1991) [Drama]
14. Boot, Das (1981) [Action, Drama, War]
15. Return of the Jedi (1983) [Action, Adventure, Romance, Sci-Fi, War]

**Overall taste:** Drama 23%, War 15%, Comedy 10%, Action 10%, Sci-Fi 10%

**Goal:** the recommender's current #1 is "Forrest Gump (1994) [Comedy, Romance, War]". Make it recommend "Quiz Show (1994) [Drama]" as #1 instead (it is now at #4).

**Explanation A:** had this user watched differently:
- replace "Fried Green Tomatoes (1991) [Drama]" (watched 13 movies ago) with "Nobody's Fool (1994) [Drama]"

**Explanation B:** had this user watched differently:
- replace "Star Wars (1977) [Action, Adventure, Romance, Sci-Fi, War]" (watched 18 movies ago) with "Red Rock West (1992) [Thriller]"


---

## Case C20

**This user's 15 most recent movies** (newest first, 32 in the history the model sees):

1. Twelve Monkeys (1995) [Drama, Sci-Fi]
2. Bob Roberts (1992) [Comedy]
3. Secret of Roan Inish, The (1994) [Adventure]
4. Professional, The (1994) [Crime, Drama, Romance, Thriller]
5. Blade Runner (1982) [Film-Noir, Sci-Fi]
6. Aliens (1986) [Action, Sci-Fi, Thriller, War]
7. Blues Brothers, The (1980) [Action, Comedy, Musical]
8. Nightmare Before Christmas, The (1993) [Children's, Comedy, Musical]
9. Apollo 13 (1995) [Action, Drama, Thriller]
10. Lone Star (1996) [Drama, Mystery]
11. Close Shave, A (1995) [Animation, Comedy, Thriller]
12. Citizen Kane (1941) [Drama]
13. Long Kiss Goodnight, The (1996) [Action, Thriller]
14. Jurassic Park (1993) [Action, Adventure, Sci-Fi]
15. Wrong Trousers, The (1993) [Animation, Comedy]

**Overall taste:** Thriller 16%, Comedy 16%, Action 12%, Drama 11%, Sci-Fi 8%

**Goal:** the recommender's current #1 is "Pulp Fiction (1994) [Crime, Drama]". Make it recommend "Groundhog Day (1993) [Comedy, Romance]" as #1 instead (it is now at #30).

**Explanation A:** had this user watched differently:
- replace "Twelve Monkeys (1995) [Drama, Sci-Fi]" (the most recent movie) with "When Harry Met Sally... (1989) [Comedy, Romance]"

**Explanation B:** had this user watched differently:
- replace "Twelve Monkeys (1995) [Drama, Sci-Fi]" (the most recent movie) with "What's Love Got to Do with It (1993) [Drama]"


---

## Case C21

**This user's 15 most recent movies** (newest first, 100 in the history the model sees):

1. Remains of the Day, The (1993) [Drama]
2. Star Trek: The Motion Picture (1979) [Action, Adventure, Sci-Fi]
3. Renaissance Man (1994) [Comedy, Drama, War]
4. Outbreak (1995) [Action, Drama, Thriller]
5. Long Kiss Goodnight, The (1996) [Action, Thriller]
6. Time to Kill, A (1996) [Drama]
7. Tombstone (1993) [Western]
8. Bram Stoker's Dracula (1992) [Horror, Romance]
9. Shining, The (1980) [Horror]
10. Black Beauty (1994) [Adventure, Children's]
11. Hellraiser: Bloodline (1996) [Action, Horror, Sci-Fi]
12. Pete's Dragon (1977) [Adventure, Animation, Children's, Musical]
13. Coneheads (1993) [Comedy, Sci-Fi]
14. Weekend at Bernie's (1989) [Comedy]
15. City Slickers II: The Legend of Curly's Gold (1994) [Comedy, Western]

**Overall taste:** Comedy 17%, Action 14%, Thriller 9%, Adventure 9%, Drama 9%

**Goal:** the recommender's current #1 is "Amadeus (1984) [Drama, Mystery]". Make it recommend "Game, The (1997) [Mystery, Thriller]" as #1 instead (it is now at #17).

**Explanation A:** had this user watched differently:
- replace "Lawnmower Man, The (1992) [Action, Sci-Fi, Thriller]" (watched 27 movies ago) with "Boogie Nights (1997) [Drama]"
- replace "Remains of the Day, The (1993) [Drama]" (the most recent movie) with "Air Force One (1997) [Action, Thriller]"

**Explanation B:** had this user watched differently:
- replace "Night of the Living Dead (1968) [Horror, Sci-Fi]" (watched 99 movies ago) with "Drop Dead Fred (1991) [Comedy, Fantasy]"
- replace "Time to Kill, A (1996) [Drama]" (watched 6 movies ago) with "Grass Harp, The (1995) [Drama]"
- replace "Remains of the Day, The (1993) [Drama]" (the most recent movie) with "Rainmaker, The (1997) [Drama]"


---

## Case C22

**This user's 15 most recent movies** (newest first, 99 in the history the model sees):

1. Maltese Falcon, The (1941) [Film-Noir, Mystery]
2. Braveheart (1995) [Action, Drama, War]
3. Gandhi (1982) [Drama]
4. Room with a View, A (1986) [Drama, Romance]
5. Babe (1995) [Children's, Comedy, Drama]
6. GoodFellas (1990) [Crime, Drama]
7. Stand by Me (1986) [Adventure, Comedy, Drama]
8. Meet Me in St. Louis (1944) [Musical]
9. Interview with the Vampire (1994) [Drama, Horror]
10. Henry V (1989) [Drama, War]
11. Once Upon a Time in the West (1969) [Western]
12. Manchurian Candidate, The (1962) [Film-Noir, Thriller]
13. Stealing Beauty (1996) [Drama]
14. Foreign Correspondent (1940) [Thriller]
15. Willy Wonka and the Chocolate Factory (1971) [Adventure, Children's, Comedy]

**Overall taste:** Drama 24%, Comedy 13%, Romance 10%, Thriller 8%, War 8%

**Goal:** the recommender's current #1 is "Sunset Blvd. (1950) [Film-Noir]". Make it recommend "High Noon (1952) [Western]" as #1 instead (it is now at #3).

**Explanation A:** had this user watched differently:
- replace "Great Dictator, The (1940) [Comedy]" (watched 37 movies ago) with "Cowboy Way, The (1994) [Action, Comedy]"
- replace "Maltese Falcon, The (1941) [Film-Noir, Mystery]" (the most recent movie) with "Muriel's Wedding (1994) [Comedy, Romance]"

**Explanation B:** had this user watched differently:
- replace "Maltese Falcon, The (1941) [Film-Noir, Mystery]" (the most recent movie) with "Adventures of Robin Hood, The (1938) [Action, Adventure]"


---

## Case C23

**This user's 15 most recent movies** (newest first, 25 in the history the model sees):

1. Boogie Nights (1997) [Drama]
2. French Kiss (1995) [Comedy, Romance]
3. Gone Fishin' (1997) [Comedy]
4. Fathers' Day (1997) [Comedy]
5. Anna Karenina (1997) [Drama, Romance]
6. Men in Black (1997) [Action, Adventure, Comedy, Sci-Fi]
7. Face/Off (1997) [Action, Sci-Fi, Thriller]
8. Return of the Jedi (1983) [Action, Adventure, Romance, Sci-Fi, War]
9. Star Wars (1977) [Action, Adventure, Romance, Sci-Fi, War]
10. Godfather, The (1972) [Action, Crime, Drama]
11. Booty Call (1997) [Comedy, Romance]
12. Beautician and the Beast, The (1997) [Comedy, Romance]
13. McHale's Navy (1997) [Comedy, War]
14. Devil's Advocate, The (1997) [Crime, Horror, Mystery, Thriller]
15. George of the Jungle (1997) [Children's, Comedy]

**Overall taste:** Comedy 18%, Romance 15%, Action 13%, Thriller 10%, Drama 8%

**Goal:** the recommender's current #1 is "Starship Troopers (1997) [Action, Adventure, Sci-Fi, War]". Make it recommend "Fly Away Home (1996) [Adventure, Children's]" as #1 instead (it is now at #3).

**Explanation A:** had this user watched differently:
- replace "English Patient, The (1996) [Drama, Romance, War]" (watched 25 movies ago) with "Moll Flanders (1996) [Drama]"

**Explanation B:** had this user watched differently:
- replace "Face/Off (1997) [Action, Sci-Fi, Thriller]" (watched 7 movies ago) with "Shall We Dance? (1996) [Comedy]"


---

## Case C24

**This user's 15 most recent movies** (newest first, 19 in the history the model sees):

1. She's the One (1996) [Comedy, Romance]
2. McHale's Navy (1997) [Comedy, War]
3. Booty Call (1997) [Comedy, Romance]
4. Beautician and the Beast, The (1997) [Comedy, Romance]
5. Volcano (1997) [Drama, Thriller]
6. Anna Karenina (1997) [Drama, Romance]
7. Mother (1996) [Comedy]
8. Crash (1996) [Drama, Thriller]
9. Air Bud (1997) [Children's, Comedy]
10. In the Company of Men (1997) [Drama]
11. Liar Liar (1997) [Comedy]
12. Scream (1996) [Horror, Thriller]
13. Evita (1996) [Drama, Musical]
14. Chasing Amy (1997) [Drama, Romance]
15. L.A. Confidential (1997) [Crime, Film-Noir, Mystery, Thriller]

**Overall taste:** Comedy 24%, Drama 21%, Romance 18%, Thriller 11%, War 8%

**Goal:** the recommender's current #1 is "Fargo (1996) [Crime, Drama, Thriller]". Make it recommend "Free Willy 3: The Rescue (1997) [Adventure, Children's, Drama]" as #1 instead (it is now at #44).

**Explanation A:** had this user watched differently:
- replace "She's the One (1996) [Comedy, Romance]" (the most recent movie) with "Cats Don't Dance (1997) [Animation, Children's, Musical]"

**Explanation B:** had this user watched differently:
- replace "She's the One (1996) [Comedy, Romance]" (the most recent movie) with "Deceiver (1997) [Crime]"


---

## Case C25

**This user's 15 most recent movies** (newest first, 29 in the history the model sees):

1. Godfather: Part II, The (1974) [Action, Crime, Drama]
2. Aliens (1986) [Action, Sci-Fi, Thriller, War]
3. Star Trek: First Contact (1996) [Action, Adventure, Sci-Fi]
4. Jeffrey (1995) [Comedy]
5. Raiders of the Lost Ark (1981) [Action, Adventure]
6. Schindler's List (1993) [Drama, War]
7. Glory (1989) [Action, Drama, War]
8. Some Kind of Wonderful (1987) [Drama, Romance]
9. Sling Blade (1996) [Drama, Thriller]
10. Reservoir Dogs (1992) [Crime, Thriller]
11. Groundhog Day (1993) [Comedy, Romance]
12. Wrong Trousers, The (1993) [Animation, Comedy]
13. Fly Away Home (1996) [Adventure, Children's]
14. Mr. Holland's Opus (1995) [Drama]
15. Forrest Gump (1994) [Comedy, Romance, War]

**Overall taste:** Drama 16%, Action 13%, Thriller 12%, Comedy 9%, Sci-Fi 8%

**Goal:** the recommender's current #1 is "Braveheart (1995) [Action, Drama, War]". Make it recommend "Speed (1994) [Action, Romance, Thriller]" as #1 instead (it is now at #30).

**Explanation A:** had this user watched differently:
- replace "Forrest Gump (1994) [Comedy, Romance, War]" (watched 15 movies ago) with "Candidate, The (1972) [Drama]"
- replace "Godfather: Part II, The (1974) [Action, Crime, Drama]" (the most recent movie) with "Under Siege (1992) [Action]"

**Explanation B:** had this user watched differently:
- replace "Wrong Trousers, The (1993) [Animation, Comedy]" (watched 12 movies ago) with "In the Line of Fire (1993) [Action, Thriller]"
- replace "Godfather: Part II, The (1974) [Action, Crime, Drama]" (the most recent movie) with "Batman (1989) [Action, Adventure, Crime, Drama]"


---

## Case C26

**This user's 15 most recent movies** (newest first, 63 in the history the model sees):

1. Monty Python and the Holy Grail (1974) [Comedy]
2. Cool Hand Luke (1967) [Comedy, Drama]
3. Clerks (1994) [Comedy]
4. Annie Hall (1977) [Comedy, Romance]
5. Heavy Metal (1981) [Action, Adventure, Animation, Horror, Sci-Fi]
6. Ghost in the Shell (Kokaku kidotai) (1995) [Animation, Sci-Fi]
7. Cat People (1982) [Horror]
8. Silence of the Lambs, The (1991) [Drama, Thriller]
9. American Werewolf in London, An (1981) [Horror]
10. Young Poisoner's Handbook, The (1995) [Crime]
11. M (1931) [Crime, Film-Noir, Thriller]
12. Pulp Fiction (1994) [Crime, Drama]
13. Abyss, The (1989) [Action, Adventure, Sci-Fi, Thriller]
14. Jaws (1975) [Action, Horror]
15. Gandhi (1982) [Drama]

**Overall taste:** Drama 22%, Action 12%, Thriller 11%, Crime 9%, Sci-Fi 9%

**Goal:** the recommender's current #1 is "Duck Soup (1933) [Comedy, War]". Make it recommend "This Is Spinal Tap (1984) [Comedy, Drama, Musical]" as #1 instead (it is now at #3).

**Explanation A:** had this user watched differently:
- replace "Cat People (1982) [Horror]" (watched 7 movies ago) with "Sleepless in Seattle (1993) [Comedy, Romance]"

**Explanation B:** had this user watched differently:
- replace "M (1931) [Crime, Film-Noir, Thriller]" (watched 11 movies ago) with "Down by Law (1986) [Comedy, Drama]"


---

## Case C27

**This user's 15 most recent movies** (newest first, 100 in the history the model sees):

1. 101 Dalmatians (1996) [Children's, Comedy]
2. Field of Dreams (1989) [Drama]
3. Strictly Ballroom (1992) [Comedy, Romance]
4. Hunt for Red October, The (1990) [Action, Thriller]
5. Truth About Cats & Dogs, The (1996) [Comedy, Romance]
6. Shaggy Dog, The (1959) [Children's, Comedy]
7. Back to the Future (1985) [Comedy, Sci-Fi]
8. Empire Strikes Back, The (1980) [Action, Adventure, Drama, Romance, Sci-Fi, War]
9. Hunchback of Notre Dame, The (1996) [Animation, Children's, Musical]
10. Love Bug, The (1969) [Children's, Comedy]
11. Cry, the Beloved Country (1995) [Drama]
12. Dr. Strangelove or: How I Learned to Stop Worrying and Love the Bomb (1963) [Sci-Fi, War]
13. Batman & Robin (1997) [Action, Adventure, Crime]
14. Star Wars (1977) [Action, Adventure, Romance, Sci-Fi, War]
15. Return of the Jedi (1983) [Action, Adventure, Romance, Sci-Fi, War]

**Overall taste:** Comedy 18%, Children's 17%, Adventure 11%, Action 9%, Animation 8%

**Goal:** the recommender's current #1 is "Space Jam (1996) [Adventure, Animation, Children's, Comedy, Fantasy]". Make it recommend "Juror, The (1996) [Drama, Thriller]" as #1 instead (it is now at #45).

**Explanation A:** had this user watched differently:
- replace "In the Army Now (1994) [Comedy, War]" (watched 90 movies ago) with "Philadelphia Story, The (1940) [Comedy, Romance]"
- replace "Robin Hood: Men in Tights (1993) [Comedy]" (watched 77 movies ago) with "Portrait of a Lady, The (1996) [Drama]"
- replace "Kid in King Arthur's Court, A (1995) [Adventure, Children's, Comedy, Fantasy, Romance, Sci-Fi]" (watched 31 movies ago) with "Portrait of a Lady, The (1996) [Drama]"
- replace "101 Dalmatians (1996) [Children's, Comedy]" (the most recent movie) with "Jude (1996) [Drama]"

**Explanation B:** had this user watched differently:
- replace "101 Dalmatians (1996) [Children's, Comedy]" (the most recent movie) with "Mary Reilly (1996) [Drama, Thriller]"


---

## Case C28

**This user's 15 most recent movies** (newest first, 100 in the history the model sees):

1. Sound of Music, The (1965) [Musical]
2. Benny & Joon (1993) [Comedy, Romance]
3. Great Race, The (1965) [Comedy, Musical]
4. Willy Wonka and the Chocolate Factory (1971) [Adventure, Children's, Comedy]
5. Wild Reeds (1994) [Drama]
6. Bread and Chocolate (Pane e cioccolata) (1973) [Drama]
7. French Twist (Gazon maudit) (1995) [Comedy, Romance]
8. Evita (1996) [Drama, Musical]
9. Jurassic Park (1993) [Action, Adventure, Sci-Fi]
10. Parent Trap, The (1961) [Children's, Drama]
11. Mask, The (1994) [Comedy, Crime, Fantasy]
12. To Live (Huozhe) (1994) [Drama]
13. Night on Earth (1991) [Comedy, Drama]
14. Clockwork Orange, A (1971) [Sci-Fi]
15. Funny Face (1957) [Comedy, Musical]

**Overall taste:** Drama 29%, Comedy 21%, Romance 15%, War 6%, Adventure 4%

**Goal:** the recommender's current #1 is "Barcelona (1994) [Comedy, Romance]". Make it recommend "Pretty Woman (1990) [Comedy, Romance]" as #1 instead (it is now at #9).

**Explanation A:** had this user watched differently:
- replace "Sound of Music, The (1965) [Musical]" (the most recent movie) with "Ghost (1990) [Comedy, Romance, Thriller]"

**Explanation B:** had this user watched differently:
- replace "Ruby in Paradise (1993) [Drama]" (watched 28 movies ago) with "Best Men (1997) [Action, Comedy, Crime, Drama]"
- replace "Wild Reeds (1994) [Drama]" (watched 5 movies ago) with "Rising Sun (1993) [Action, Drama, Mystery]"
- replace "Sound of Music, The (1965) [Musical]" (the most recent movie) with "Treasure of the Sierra Madre, The (1948) [Adventure]"


---

## Case C29

**This user's 15 most recent movies** (newest first, 63 in the history the model sees):

1. G.I. Jane (1997) [Action, Drama, War]
2. U Turn (1997) [Action, Crime, Mystery]
3. Star Trek: First Contact (1996) [Action, Adventure, Sci-Fi]
4. Willy Wonka and the Chocolate Factory (1971) [Adventure, Children's, Comedy]
5. Twister (1996) [Action, Adventure, Thriller]
6. Kingpin (1996) [Comedy]
7. Smilla's Sense of Snow (1997) [Action, Drama, Thriller]
8. Hunchback of Notre Dame, The (1996) [Animation, Children's, Musical]
9. Ransom (1996) [Drama, Thriller]
10. Time to Kill, A (1996) [Drama]
11. Private Parts (1997) [Comedy, Drama]
12. Broken Arrow (1996) [Action, Thriller]
13. James and the Giant Peach (1996) [Animation, Children's, Musical]
14. Beavis and Butt-head Do America (1996) [Animation, Comedy]
15. Birdcage, The (1996) [Comedy]

**Overall taste:** Drama 18%, Thriller 14%, Action 12%, Comedy 12%, Romance 10%

**Goal:** the recommender's current #1 is "Devil's Own, The (1997) [Action, Drama, Thriller, War]". Make it recommend "Devil's Advocate, The (1997) [Crime, Horror, Mystery, Thriller]" as #1 instead (it is now at #2).

**Explanation A:** had this user watched differently:
- replace "Celluloid Closet, The (1995) [Documentary]" (watched 43 movies ago) with "Kissed (1996) [Romance]"

**Explanation B:** had this user watched differently:
- replace "Celluloid Closet, The (1995) [Documentary]" (watched 43 movies ago) with "English Patient, The (1996) [Drama, Romance, War]"
- replace "White Squall (1996) [Adventure, Drama]" (watched 38 movies ago) with "Great Expectations (1998) [Drama, Romance]"


---

## Case C30

**This user's 15 most recent movies** (newest first, 21 in the history the model sees):

1. Mother (1996) [Comedy]
2. Peacemaker, The (1997) [Action, Thriller, War]
3. English Patient, The (1996) [Drama, Romance, War]
4. Spawn (1997) [Action, Adventure, Sci-Fi, Thriller]
5. Jungle2Jungle (1997) [Children's, Comedy]
6. Life Less Ordinary, A (1997) [Romance, Thriller]
7. Evita (1996) [Drama, Musical]
8. Saint, The (1997) [Action, Romance, Thriller]
9. Devil's Own, The (1997) [Action, Drama, Thriller, War]
10. Lost Highway (1997) [Mystery]
11. G.I. Jane (1997) [Action, Drama, War]
12. Chasing Amy (1997) [Drama, Romance]
13. In & Out (1997) [Comedy]
14. Seven Years in Tibet (1997) [Drama, War]
15. Scream (1996) [Horror, Thriller]

**Overall taste:** Drama 21%, Thriller 15%, Action 12%, War 12%, Romance 8%

**Goal:** the recommender's current #1 is "Liar Liar (1997) [Comedy]". Make it recommend "McHale's Navy (1997) [Comedy, War]" as #1 instead (it is now at #29).

**Explanation A:** had this user watched differently:
- replace "Life Less Ordinary, A (1997) [Romance, Thriller]" (watched 6 movies ago) with "Mortal Kombat: Annihilation (1997) [Action, Adventure]"
- replace "English Patient, The (1996) [Drama, Romance, War]" (watched 3 movies ago) with "Kids in the Hall: Brain Candy (1996) [Comedy]"

**Explanation B:** had this user watched differently:
- replace "Life Less Ordinary, A (1997) [Romance, Thriller]" (watched 6 movies ago) with "187 (1997) [Drama]"
- replace "Mother (1996) [Comedy]" (the most recent movie) with "Excess Baggage (1997) [Adventure, Romance]"

