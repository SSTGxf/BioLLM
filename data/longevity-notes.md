# How I think about biology

Written for Seth, Dec 7 2026, from a morning working through epigenetic reprogramming, senolytics, and cancer genetics with Muse. Paste any section to another AI to get it up to speed on how I think and what I already know.

## 1. How I think

I think in systems. I learn fast when I am interested in something. I trace how things work from first principles, find the mechanism, then ask what breaks it.

I am autistic and ADHD. That means I am strong at pattern recognition, systemizing, and going deep on one topic, and I make fast associative leaps between ideas. Think of it like two processors. One does slow deliberate logic, like a Ryzen 5950X, and the other gives fast intuitive answers, like a neuromorphic chip.

When you work with me, give me the mechanism, not just the conclusion. Do not dumb things down. Let me reason through it and check my reasoning. Tell me specifically where I am right and where I am wrong. I learn by asking questions and testing ideas, not by being told facts.

## 2. How I think about biology

I treat biology like a system I am debugging. I find the mechanism, trace the chain of cause and effect, then look for the weak point. I do the same thing with code and hardware. Biology is just another system with parts that interact.

This morning I reasoned through epigenetic reprogramming, senolytics, immune privilege, and cancer genetics. I figured out on my own that whole body chemical reprogramming cannot work because different tissues have different receptors. I spotted that Unity's BCL-xL drug failed because of the approach, not the method. I connected zombie cells to bacteria, and tumor support cells to pawns protecting a boss.

When we talk biology, give me open problems to reason through, not lectures. Ask me questions and let me answer, then tell me where I am right and where I am wrong and why. I learn by testing my own reasoning against the real science, not by memorizing facts.

## 3. What I now understand

### ER-100, the eye reprogramming trial

ER-100 is from Life Biosciences. It is a gene therapy for glaucoma that uses partial epigenetic reprogramming to restore vision, not just lower eye pressure. It delivers three Yamanaka factors, OCT4, SOX2, and KLF4, into the eye with an AAV vector, then turns them on with 56 days of doxycycline.

Phase 1 results came out Oct 8 2026. Three people got the low dose. No dose limiting toxicities, no serious adverse events. Two of three had visual field improvement, with at least 28 percent of tested locations improving by more than 4 dB. The safety board approved escalation to the higher dose. Trial ID NCT07290244, up to 18 people total, primary completion estimated May 2027.

The catch is that this is a tiny open label trial, so it does not prove efficacy yet. Perimetry has test retest variability and learning effects. The 17 FDA approved glaucoma drugs only lower eye pressure. ER-100 is the first human attempt to restore function in surviving retinal ganglion cells.

### YB002, the brain version

YB002 is from YouthBio Therapeutics. Same idea, different organ. It delivers all four Yamanaka factors, OCT4, SOX2, KLF4, and c-MYC, into the brain for Alzheimer's. In mice it reversed Alzheimer's pathology, reduced epigenetic aging, and rescued memory and learning. It is still preclinical. In September 2025 the FDA gave positive INTERACT feedback, agreeing the mouse data support a first human trial. Manufacturing and toxicology work comes first.

### OSK versus OSKM, why the fourth factor is the dangerous one

OSK is safe because it only rolls back epigenetic drift. The three factors reset the methylation marks that drifted with age, but they stop before the cell loses its identity. The cell stays a neuron or a retinal cell, just a younger version.

OSKM adds c-Myc, which is an oncogene. It drives proliferation globally and overrides safety checks like p53. And full reprogramming goes all the way back to pluripotency, so the cell forgets what it is and becomes a stem cell. In an adult body pluripotent cells form teratomas.

The failure mode is two things at once. Myc removes the brakes, and full reprogramming erases identity. Partial reprogramming is rolling back config drift. Full reprogramming is reinstalling the OS, and the cell does not know what it is anymore.

### Senolytics, the cleanup crew

Senescent cells, or zombie cells, stop dividing but refuse to die. They pump out inflammatory signals, the SASP, that damage tissue around them. The immune system clears them when you are young, but it slows with age, so they pile up.

Senolytics kill zombie cells by blocking the survival pathways they depend on. Healthy cells do not lean on those same pathways, so they are mostly spared. You do not take them daily. It is hit and run, a short course, then weeks off, because zombie cells take weeks to build back up.

The main ones are dasatinib plus quercetin, and fisetin, a flavonoid in strawberries and apples. Animal data is strong. Human data is still small pilot trials only. No senolytic is FDA approved for aging.

### Why senescent cell clearance fails, all five at once

Clearance is the immune system finding zombie cells and killing them. It breaks down in five places at once.

1. Immune exhaustion. NK cells and macrophages lose efficiency with age. The garbage collector slows down.
2. Zombie cells actively suppress attack. They express molecules like CD47 and HLA-E that block NK cell killing. The process enters a protected mode.
3. The SASP signal becomes noisy. The SASP is supposed to call immune cells to the problem, but when too many zombie cells signal at once, the inflammation impairs the immune cells that show up. Logs flooding the system until debugging is impossible.
4. Tissue microenvironments shield them. Fibrotic tissue, ECM changes, and stromal cells create physical and chemical barriers. Immune cells cannot reach the zombie cells, or get shut down when they do. A corrupted subsystem hiding faulty processes.
5. Senescent immune cells exist too. Macrophages and T cells can become senescent themselves, stop working, and start secreting SASP. The garbage collector becomes part of the garbage.

Clearance does not fail for one reason. All five happen at the same time and feed into each other.

### UBX0101 and UBX1325, the method works, the approach was wrong

UBX0101 was Unity Biotechnology's first senolytic, an MDM2/p53 inhibitor injected into the knee for osteoarthritis. Phase 1 looked promising, 48 people, open label, less pain. Phase 2 was the real test, 183 people, randomized and placebo controlled, and there was no difference on the WOMAC pain score at 12 weeks. Knee osteoarthritis has a huge placebo response, even saline injected into the knee makes people feel better. Unity killed it in 2020 and shares dropped 60 percent that August.

UBX1325, also called foselutoclax, was the second one. It blocks BCL-xL, a survival pathway zombie cells depend on, injected into the eye for diabetic macular edema and wet AMD. Phase 2b ASPIRE, published Dec 4 2026, 52 patients versus aflibercept, plus 5.2 letters at 24 weeks and plus 5.5 at 36 weeks, numerically as good or better than aflibercept at 8 of 9 timepoints, but it missed noninferiority at weeks 20 and 24 by a small margin. It hit noninferiority at week 36. Safe, no one had to stop treatment.

Unity still died. They announced the results and laid off the entire workforce on the same day in May 2025, and dissolved in September 2025. A drug with no sponsor never gets a Phase 3.

BCL-xL has a catch that limits where it can be used. Platelets need BCL-xL to survive, so blocking it through the whole body kills platelets. That is why UBX1325 only worked as a tiny dose in the eye, a closed compartment. Other routes exist, PROTACs like DT2216 that spare platelets, and different targets like dasatinib plus quercetin that platelets do not depend on.

My conclusion is that the method is there and the approach was wrong. Unity went head to head against aflibercept, a standard drug that already works well. A drug that ties the standard does not get funded. The smarter fight is patients anti VEGF does not help, or use it as an add on, or pick the subgroup that responds best.

### p53, the same protein in two opposite roles

p53 sits in the middle of both reprogramming and senolytics. In reprogramming, p53 is a barrier. It fights against Myc and makes reprogramming harder, which is why suppressing p53 makes iPSCs form more easily but also raises cancer risk. In UBX0101, p53 is the weapon. The drug blocks MDM2 from binding p53, p53 rises, and the senescent cell dies. Same protein, opposite roles.

### Immune privilege and the eye

The eye is immune privileged. The blood retina barrier physically blocks immune cells and antibodies from getting in, and the eye actively suppresses immune responses through a process called ACAID. It evolved this way because the eye is too delicate for inflammation. If the retina swells, you go blind.

The catch is sequestered proteins. Some proteins inside the eye were never shown to the immune system during development, because they were hidden behind the barrier. If the barrier breaks, the immune system sees them for the first time and treats them as foreign. The classic example is sympathetic ophthalmia, where an injury to one eye leads the immune system to attack both eyes.

This is why ER-100 works as an eye injection. The AAV vector and the OSK genes survive because the immune system is not actively patrolling there. The steroid taper keeps inflammation down so the injection itself does not break the barrier, and the doxycycline switch limits how long the foreign genes are on. If privilege broke, the immune system could destroy the treated retinal cells. The eye is safe because it is hidden, not because it is invincible.

### Why a whole body reprogramming pill does not work yet

Different tissues have different receptors, different epigenetic states, and different sensitivity to the same factors. Too much reprogramming in one place and cells dedifferentiate or turn cancerous, too little somewhere else and nothing happens. Plus the blood brain barrier blocks most chemicals from the brain entirely.

The Gladyshev lab tested this properly in normal middle aged mice, published in Aging Cell, February 2026. Low dose did nothing to the transcriptomic age of kidney or liver. High dose made the mice lose so much weight and body condition they had to be euthanized, with livers and kidneys full of lipid droplets plus mitochondrial stress. The therapeutic window was empty.

Sinclair's lab has an oral cocktail called SL-100, three molecules, claimed to extend mouse lifespan 35 to 40 percent. Presented October 1, the median gain was 15.4 percent, p value 0.066, not statistically significant, five or six animals, ingredients secret, no paper. They are using AI to screen 60 billion molecules for a single pill version, targeting human trials in 2027. It is still unproven.

### The body is locked down, and that is why we are safe

Your body gets thousands of mutations every day, and almost all of them get caught. DNA repair fixes the damage first. If that fails, checkpoints stop the cell from dividing. If that fails, p53 triggers death or senescence. If that fails, the immune system hunts the abnormal cell. Cancer only happens when a cell breaks through all of them in a row, which is why it usually takes five to eight driver mutations, not one.

The fast ways the body can kill you are the protection systems misfiring. A clot that should save you blocks your heart or brain. An immune overreaction closes your airway. The heart's electrical signal misfires and it quivers instead of pumping. A weak blood vessel bursts. The safeguards are the danger too.

### Parallel approaches

ER-100 and YB002 are separate companies, Life Biosciences and YouthBio, and companies do not share IP with competitors. But the science is shared through publishing and conferences, and competition speeds things up.

Two approaches lead to more potential breakthroughs and potentially safer results. If you only fund one approach and it fails, you learn nothing except that one path did not work. With several approaches running at once, each tests a different hypothesis about how to apply the same core idea. ER-100 bets local eye delivery works. YB002 bets brain delivery works. SL-100 bets a systemic pill works. Turn Bio bets mRNA delivery works. If three fail and one works, you have your answer. That is portfolio theory for science.

### Other things worth researching next

Altos Labs, the big one, 3 billion dollars, Yamanaka himself is involved, partial reprogramming in animals, no human trials yet. Turn Biotechnologies, mRNA delivery of OSK, no virus, no DNA integration. NewLimit, machine learning to find reprogramming factors, aiming at liver and immune cells. Retro Biosciences, autophagy and reprogramming.

Rapamycin, mTOR inhibitor, the most proven lifespan drug in animals, extends mouse lifespan 10 to 15 percent, human trial called PEARL is running. Metformin, the TAME trial. Thymus regeneration, the TRIIM trial, growth hormone plus DHEA plus metformin regrew the thymus and reversed epigenetic age about 2.5 years in nine men. NAD plus boosters, NMN and NR, human results mixed. Urolithin A, improves mitophagy and muscle endurance in older adults. Senomorphics, which quiet the SASP instead of killing the cell. Epigenetic clocks, Horvath clock, GrimAge, DunedinPACE. Sinclair's book Lifespan, 2019. SENS and Aubrey de Grey, repair the seven types of damage one by one.

Shinya Yamanaka is the legend this is all built on. In 2006 he turned adult skin cells back into stem cells with four factors, Oct4, Sox2, Klf4, and c-Myc. Nobel Prize in 2012, shared with John Gurdon. He was an orthopedic surgeon before he switched to research, and now advises Altos Labs.

### The summer of 2006, two datasets side by side

GSE5230 is the HepG2 experiment Seth found on Dec 8 2026. Dannenberg and Edenberg treated liver cancer cells with 5-aza-dC, TSA, or both, and measured the result on Affymetrix HG-U133 Plus 2.0 microarrays. The paper was received Mar 24 2006 and accepted Jul 19 2006, in BMC Genomics. 5-aza-dC changed 1504 probe sets, TSA changed 535, and the combination changed 1929, all at p less than 0.01. 5-aza-dC alone turned on 211 probe sets that were completely silent before, including imprinted genes like H19 and NNAT, and fetal liver genes like CYP3A4 and CYP3A5. The point is the same one from this morning. DNA methylation was the main lock holding those genes off, and removing it reactivated a fetal liver program in a dish.

GSE5259 is the Yamanaka experiment. Takahashi and Yamanaka, Cell, volume 126, pages 663 to 676. The paper was published online Aug 10 2006, in the Aug 25 issue. Its microarray ran over 10,517 probes, and the iPS cells clustered with embryonic stem cells, away from fibroblasts. That clustering is the proof that four factors rewound the cell. GSE5229 is not the Yamanaka series. GSE5259 is.

So the two datasets landed in the same summer, and they are the same idea from two directions. GSE5230 shows that stripping methylation can switch silenced genes back on. GSE5259 shows that adding four factors can rewind a whole cell. One is chemistry unlocking genes, the other is factors resetting identity. ER-100 is the descendant of both, using OSK to roll back methylation drift in a living eye instead of a dish.

## 4. Questions I still want to work through

1. If senolytics work, why can you not just take them every day like a vitamin?
2. If you reprogrammed a neuron to be younger, would it keep its memories?
3. Why can you not just transplant young stem cells into an old body to replace the old ones?
4. What is the difference between lifespan and healthspan, and why does it matter which one a drug extends?
5. The epigenetic clock measures biological age from methylation patterns. Could a drug make the clock read younger without actually making you younger?
6. If you could reset the age of your immune system back to young, would that fix the zombie cell problem by itself?
