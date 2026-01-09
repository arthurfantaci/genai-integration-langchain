MATCH (m:Movie)-[:IN_GENRE]->(g:Genre)<-[:RATED]-(u:User)
WHERE g.name = 'Horror'
RETURN m.title AS movieTitle, max(u.rating) AS highestRating
ORDER BY highestRating DESC
LIMIT 1
