#!/usr/bin/env python
# Implementation of collaborative filtering recommendation engine

from recommendation_data import dataset
from math import sqrt

def similarity_score(person1,person2):
	# Returns ratio Euclidean distance score of person1 and person2 
	both_viewed = {}		# To get both rated items by person1 and person2

	for item in dataset[person1]:
		if item in dataset[person2]:
			both_viewed[item] = 1

	# Conditions to check they both have an common rating items
	if len(both_viewed) == 0:
		return 0

	# Finding Euclidean distance
	sum_of_eclidean_distance = sum([pow(dataset[person1][item] - dataset[person2][item],2) for item in both_viewed])

	return 1/(1+sqrt(sum_of_eclidean_distance))



def pearson_correlation(person1,person2):
	# To get both rated items
	both_rated = {}
	for item in dataset[person1]:
		if item in dataset[person2]:
			both_rated[item] = 1

	number_of_ratings = len(both_rated)		
	
	# Checking for number of ratings in common
	if number_of_ratings == 0:
		return 0

	# Add up all the preferences of each user
	person1_preferences_sum = sum([dataset[person1][item] for item in both_rated])
	person2_preferences_sum = sum([dataset[person2][item] for item in both_rated])

	# Sum up the squares of preferences of each user
	person1_square_preferences_sum = sum([pow(dataset[person1][item],2) for item in both_rated])
	person2_square_preferences_sum = sum([pow(dataset[person2][item],2) for item in both_rated])

	# Sum up the product value of both preferences for each item
	product_sum_of_both_users = sum([dataset[person1][item] * dataset[person2][item] for item in both_rated])

	# Calculate the pearson score
	numerator_value = product_sum_of_both_users - (person1_preferences_sum*person2_preferences_sum/number_of_ratings)
	denominator_value = sqrt((person1_square_preferences_sum - pow(person1_preferences_sum,2)/number_of_ratings) * (person2_square_preferences_sum -pow(person2_preferences_sum,2)/number_of_ratings))
	if denominator_value == 0:
		return 0
	else:
		r = numerator_value/denominator_value
		return r 

def most_similar_users(person,number_of_users):
	# returns the number_of_users (similar persons) for a given specific person.
	scores = [(pearson_correlation(person,other_person),other_person) for other_person in dataset if  other_person != person ]
	
	# Sort the similar persons so that highest scores person will appear at the first
	scores.sort()
	scores.reverse()
	return scores[0:number_of_users]

def user_reommendations(person):

	# Gets recommendations for a person by using a weighted average of every other user's rankings
	totals = {}
	simSums = {}
	rankings_list =[]
	for other in dataset:
		# don't compare me to myself
		if other == person:
			continue
		sim = pearson_correlation(person,other)
		#print(">>>>>>>",sim)

		# ignore scores of zero or lower
		if sim <=0: 
			continue
		for item in dataset[other]:

			# only score movies i haven't seen yet
			if item not in dataset[person] or dataset[person][item] == 0:

			# Similrity * score
				totals.setdefault(item,0)
				totals[item] += dataset[other][item]* sim
				# sum of similarities
				simSums.setdefault(item,0)
				simSums[item]+= sim

		# Create the normalized list

	rankings = [(total/simSums[item],item) for item,total in totals.items()]
	rankings.sort()
	rankings.reverse()
	# returns the recommended items
	recommendataions_list = [recommend_item for score,recommend_item in rankings]
	return recommendataions_list
		
def calculateSimilarItems(prefs,n=10):
        # Create a dictionary of items showing which other items they
        # are most similar to.
        result={}
        # Invert the preference matrix to be item-centric
        itemPrefs=transformPrefs(prefs)
        c=0
        for item in itemPrefs:
                # Status updates for large datasets
                c+=1
                if c%100==0: print("%d / %d" % (c,len(itemPrefs)))
                # Find the most similar items to this one
                scores=topMatches(itemPrefs,item,n=n,similarity=sim_distance)
                result[item]=scores
        return result

# ---------------- Funzioni di stampa ----------------

# Titoli abbreviati, come nella Tabella 2.2
nomi_brevi = {'The Night Listener': 'Night', 'Lady in the Water': 'Lady', 'Just My Luck': 'Luck'}

# Valori della Tabella 2.2: (Total, Sim. Sum, Total/Sim. Sum)
tabella_2_2 = {'The Night Listener': (12.89, 3.84, 3.35),
	'Lady in the Water': (8.38, 2.95, 2.83),
	'Just My Luck': (8.07, 3.18, 2.53)}

def calcola_tabella(person, similarity):
	# Similarita' di tutti gli altri utenti rispetto a person
	sims = {other: similarity(person, other) for other in dataset if other != person}

	# Film che person non ha ancora visto
	items = []
	for other in sims:
		for item in dataset[other]:
			if item not in items and dataset[person].get(item, 0) == 0:
				items.append(item)

	# Totali: come in user_reommendations, solo utenti con similarita' > 0
	totals = {item: 0 for item in items}
	sim_sums = {item: 0 for item in items}
	for other, sim in sims.items():
		if sim <= 0:
			continue
		for item in items:
			if item in dataset[other]:
				totals[item] += dataset[other][item] * sim
				sim_sums[item] += sim

	previsioni = {item: totals[item] / sim_sums[item] for item in items if sim_sums[item] > 0}
	# Film ordinati dal voto previsto piu' alto al piu' basso
	items = sorted(previsioni, key=previsioni.get, reverse=True)
	return sims, items, totals, sim_sums, previsioni

def stampa_tabella(person, similarity=pearson_correlation):
	sims, items, totals, sim_sums, previsioni = calcola_tabella(person, similarity)

	intestazione = "%-20s%8s" % ("Critic", "Sim.")
	for item in items:
		nome = nomi_brevi.get(item, item)
		intestazione += "%8s%10s" % (nome, "S.x" + nome)
	linea = "-" * len(intestazione)

	print("\nTabella per %s (similarita': %s)" % (person, similarity.__name__))
	print(linea)
	print(intestazione)
	print(linea)

	for other, sim in sims.items():
		nome_utente = other if sim > 0 else other + " (*)"
		riga = "%-20s%8.2f" % (nome_utente, sim)
		for item in items:
			if item in dataset[other]:
				voto = dataset[other][item]
				riga += "%8.1f%10.2f" % (voto, voto * sim)
			else:
				riga += "%8s%10s" % ("-", "-")
		print(riga)

	print(linea)
	for etichetta, valori in (("Total", totals), ("Sim. Sum", sim_sums), ("Total/Sim. Sum", previsioni)):
		riga = "%-28s" % etichetta
		for item in items:
			riga += "%18.2f" % valori[item]
		print(riga)
	print(linea)
	if any(sim <= 0 for sim in sims.values()):
		print("(*) similarita' <= 0: utente mostrato ma escluso dai totali")

def confronta_con_tabella_2_2(person='Toby'):
	sims, items, totals, sim_sums, previsioni = calcola_tabella(person, pearson_correlation)

	print("\nConfronto con la Tabella 2.2")
	print("%-20s%-16s%10s%10s  %s" % ("Film", "Valore", "Ottenuto", "Atteso", "Esito"))
	for item, attesi in tabella_2_2.items():
		ottenuti = (totals[item], sim_sums[item], previsioni[item])
		for etichetta, ottenuto, atteso in zip(("Total", "Sim. Sum", "Total/Sim. Sum"), ottenuti, attesi):
			diff = abs(round(ottenuto, 2) - atteso)
			# il libro somma valori gia' arrotondati: si tollera uno scarto di 0.01
			esito = "OK" if diff < 0.001 else "OK (arrotond.)" if diff < 0.011 else "DIVERSO"
			print("%-20s%-16s%10.2f%10.2f  %s" % (item, etichetta, ottenuto, atteso, esito))

def stampa_top_film(person, similarity=pearson_correlation, n=3):
	sims, items, totals, sim_sums, previsioni = calcola_tabella(person, similarity)

	print("\nPrimi %d film suggeriti a %s (similarita': %s)" % (n, person, similarity.__name__))
	for posizione, item in enumerate(items[:n], 1):
		print("%d. %-22s voto previsto: %.2f" % (posizione, item, previsioni[item]))

# ---------------- Stima con voto medio (formula con mu) ----------------

def voto_medio(person):
	return sum(dataset[person].values()) / len(dataset[person])

def previsioni_con_media(person, similarity=pearson_correlation, solo_positive=True):
	# r_ki = mu_k + somma( sim(k,j) * (r_ji - mu_j) ) / somma( sim(k,j) )
	numeratori = {}
	denominatori = {}
	for other in dataset:
		if other == person:
			continue
		sim = similarity(person, other)
		if solo_positive and sim <= 0:
			continue
		for item in dataset[other]:
			if dataset[person].get(item, 0) == 0:
				numeratori.setdefault(item, 0)
				denominatori.setdefault(item, 0)
				numeratori[item] += sim * (dataset[other][item] - voto_medio(other))
				denominatori[item] += sim

	return {item: voto_medio(person) + numeratori[item] / denominatori[item]
		for item in numeratori if denominatori[item] != 0}

# ---------------- Funzioni di confronto ----------------

def confronta_similarita(person=None):
	# Confronta Pearson ed Euclidea: per un utente, oppure per tutte le coppie
	utenti = list(dataset)
	if person is None:
		coppie = [(a, b) for i, a in enumerate(utenti) for b in utenti[i+1:]]
	else:
		coppie = [(person, b) for b in utenti if b != person]

	pearson = [pearson_correlation(a, b) for a, b in coppie]
	euclidea = [similarity_score(a, b) for a, b in coppie]

	# posizione in classifica: 1 = coppia piu' simile
	def posizioni(valori):
		return [1 + sum(altro > v for altro in valori) for v in valori]

	print("\nConfronto delle misure di similarita'")
	print("%-36s%9s%6s%10s%6s" % ("Utenti", "Pearson", "Pos.", "Euclidea", "Pos."))
	for (a, b), p, pos_p, e, pos_e in zip(coppie, pearson, posizioni(pearson), euclidea, posizioni(euclidea)):
		print("%-36s%9.2f%6d%10.2f%6d" % (a + " - " + b, p, pos_p, e, pos_e))

def confronta_previsioni(person, n=3):
	metodi = [calcola_tabella(person, pearson_correlation)[4],
		calcola_tabella(person, similarity_score)[4],
		previsioni_con_media(person)]
	# i film sono ordinati secondo l'esercizio 1
	items = sorted(metodi[0], key=metodi[0].get, reverse=True)

	print("\nConfronto delle previsioni per %s" % person)
	print("%-22s%12s%12s%14s" % ("Film", "A: Pears.", "B: Eucl.", "C: Media"))
	for item in items[:n]:
		print("%-22s%12.2f%12.2f%14.2f" % ((item,) + tuple(m[item] for m in metodi)))

def stampa_top_film_con_media(person, n=3, solo_positive=True):
	previsioni = previsioni_con_media(person, pearson_correlation, solo_positive)
	items = sorted(previsioni, key=previsioni.get, reverse=True)

	utenti = "solo similarita' > 0" if solo_positive else "tutti gli utenti"
	print("\nPrimi %d film per %s con voto medio (%s)" % (n, person, utenti))
	for posizione, item in enumerate(items[:n], 1):
		print("%d. %-22s voto previsto: %.2f" % (posizione, item, previsioni[item]))

print (user_reommendations('Toby'))
stampa_tabella('Toby')
confronta_con_tabella_2_2('Toby')
stampa_top_film('Toby')

print("\n --- Similarità con Distanza Euclidea:")
stampa_tabella('Toby', similarity_score)
stampa_top_film('Toby', similarity_score)

confronta_similarita('Toby')
stampa_top_film_con_media('Toby')
confronta_previsioni('Toby')