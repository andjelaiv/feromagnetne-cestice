# Detekcija feromagnetnih čestica na mikroskopskim slikama

**Anđela Ivanović 8/23 D**

Cilj projekta je pronalaženje pojedinačnih feromagnetnih čestica na mikroskopskim slikama i određivanje njihovih geometrijskih karakteristika.

Projekat je realizovan u Pythonu korišćenjem biblioteka OpenCV i NumPy, primjenom klasičnih metoda obrade slike.

## Pokretanje

Projekat je testiran na Python verziji 3.11.9.

Komande se izvršavaju iz glavnog foldera projekta.

```bash
pip install -r requirements.txt
python src/detect.py
python grade.py gt/ predictions/
```

Za provjeru rezultata potrebno je dodati folder `gt/` sa referentnim CSV fajlovima iz materijala zadatka.

## Struktura projekta

| Fajl / folder | Opis |
|---|---|
| `images/` | Ulazne mikroskopske slike |
| `src/detect.py` | Implementacija algoritma za detekciju čestica |
| `predictions/` | CSV fajlovi sa rezultatima detekcije |
| `results/` | Slike sa označenim česticama |
| `grade.py` | Skripta za provjeru rezultata |
| `requirements.txt` | Potrebne biblioteke |

## Postupak detekcije

### 1. Predobrada slike

Zbog karakteristične crvenkaste boje čestica izdvaja se crveni kanal slike i kombinuje sa sivoskaliranom slikom. Crvenom kanalu se dodjeljuje veća težina kako bi se čestice lakše razlikovale od pozadine.

Za smanjenje šuma koristi se Gausov filter.

### 2. Binarizacija

Kako se osvijetljenost razlikuje od slike do slike, koristi se Otsu metoda kojom se automatski određuje prag binarizacije za svaku sliku.

Na dobijenoj binarnoj slici bijeli pikseli predstavljaju potencijalne čestice, dok crni predstavljaju pozadinu.

### 3. Morfološka obrada

Nakon binarizacije primjenjuje se morfološko otvaranje, koje se sastoji od erozije i dilatacije. Na ovaj način uklanjaju se sitni bijeli regioni i smanjuje uticaj preostalog šuma.

### 4. Izdvajanje granica između čestica

Jedan od problema pri detekciji je to što se susjedne čestice često dodiruju i nakon binarizacije ostaju spojene.

Zbog toga se porede dvije verzije sivoskalirane slike sa različitim stepenom Gausovog zamućenja. Djelovi koji su znatno tamniji od svoje okoline uklanjaju se iz binarne maske kako bi se čestice lakše razdvojile.

### 5. Pronalaženje i razdvajanje čestica

Pomoću povezanih komponenti i 8-susjedstva pronalaze se pojedinačni regioni. Regionima čija je površina manja od 100 piksela ne pristupa se u daljoj obradi.

Za razdvajanje čestica koje su i dalje spojene koristi se transformacija udaljenosti (distance transform). Za svaki piksel regiona računa se udaljenost od najbližeg piksela pozadine.

Na osnovu dobijenih udaljenosti izdvajaju se unutrašnji djelovi čestica, odnosno jezgra. Svaki piksel regiona zatim se dodjeljuje najbližem jezgru, čime se omogućava razdvajanje spojenih čestica.

### 6. Određivanje geometrijskih karakteristika

Za svaku izdvojenu česticu pomoću funkcije `cv2.minAreaRect()` određuje se minimalni rotirani pravougaonik iz kojeg se dobijaju koordinate centra, dužine stranica i ugao orijentacije.

Površina čestice računa se brojanjem piksela koji joj pripadaju. Dobijene vrijednosti se upisuju u CSV fajlove u formatu definisanom u zadatku.

## Rezultati

Rezultati dobijeni pokretanjem skripte `grade.py` nad svih šest ulaznih slika:

| Slika | Detektovano | Referentno | mean_f1 |
|---|---:|---:|---:|
| V1 | 754 | 737 | 0.8390 |
| V2 | 937 | 913 | 0.8117 |
| V3 | 516 | 463 | 0.5645 |
| V4 | 786 | 858 | 0.6855 |
| V5 | 447 | 399 | 0.5239 |
| V6 | 582 | 558 | 0.8161 |
| **Prosjek** | | | **0.7068** |

Najbolji rezultat ostvaren je na slici V1. Najviše problema pri detekciji predstavljale su slike V3 i V5 zbog velikog broja spojenih čestica i slabije izraženih granica između njih.

## Primjer detekcije na slici V1

![Detektovane čestice](results/V1.png)