# Final presentation script (English)

Project: Learning to paint shadows (I665E, AI for Drawing). Zeyu Cai and Dinesh [surname].

One slide per section, in deck order. About 12 to 13 minutes at a normal pace.

Placeholders to fill in: Dinesh's surname; the study result (N = __). Slides 3 and 16 say there are no participant results yet; change them once there are.

## 1. Learning to paint shadows

Hello everyone, I am Zeyu Cai, and this is my project with Dinesh for AI for Drawing. In one sentence: we built a game that teaches people where shadows fall on an anime face. The system gives a light, the learner paints the shadow, and then the system shows the answer. Today I follow the logic of the course: why this background, what problem, what is new, how it works, what it achieves, and what is next. The picture on the right is a first taste of the evidence: our engine's shadow compared with the real 3D shadow for one light. Purple is where the two agree.

## 2. Shadows give volume, and they are hard to learn

Let me start with why. Shadows give a drawing its volume, but they are hard to learn for three reasons. First, a shadow is a physical answer: where it falls depends on the light direction and on the shape of the face, the nose, the cheek, the hair and the neck. Second, learners cannot check themselves. A tutorial shows one light; if you paint a different light, nothing tells you whether your shadow is right. Third, most drawing AI hands over a finished picture, so the learner never practises reading the light. Our angle is the opposite: use AI to help someone learn to paint shadows, not to paint them for the learner.

## 3. Learners cannot check a shadow against the light

This leads to the problem. A learner has no reference to check a shadow against the light. So we focus on three questions, in order. Question one: can a physics engine give a checkable shadow for any light on an anime face? Question two: can AI extend that to characters the learner brings, and explain mistakes without inventing facts? Question three: does explained feedback help more than a score alone? I will be direct: the study for question three is designed and the tool is ready, but we do not have participant results yet, so I will not claim a learning effect. We keep the scope narrow: one directional light, the face, neck and hair of an anime character, and an iPad plus a laptop.

## 4. Three ideas in this project

This is the part I want to stress. Idea one: a reference that follows the dial. The physics engine turns a height map, a normal map and part labels into form shadow and cast shadow for any light direction, and we check it against Unity ray-cast truth. Idea two: AI that stays grounded. SAM 3, background matting and sketch-to-character let learners practise on faces they bring. The language-model coach may only use facts the engine produced, and a program checks that its numbers appear in those facts. Idea three: paint first, then reveal. The learner paints, then the answer and a score appear, and a coach picks the next light from the learner's history. The contrast with typical drawing AI is the role: here the human draws, the engine gives the truth, and the AI examines, explains and chooses the next light.

## 5. iPad for painting, laptop for engine and AI

Here is the whole system. The iPad runs a web page for painting: canvas layers, lasso, brush and eraser, a light dial, and the Rounds and Test screens. It talks over a WebSocket to a Python server on a laptop, which has three jobs. The reference engine loads the face maps and returns shadow polygons and the score for the current light. The AI parts handle new characters: matting, SAM 3 part segmentation and sketch-to-character generation; and the coach, which calls Claude Haiku 5.5 from the server, with the API key kept only in the server's environment. Every attempt is saved with its light, strokes, participant ID and group, and an offline script scores the saves. The point to remember is where AI sits: before the engine, to prepare new characters, and after it, to explain. The engine alone decides what is correct.

## 6. One round: light, paint, reveal, explain

This is one round of play. One: the system gives a light, shown as an arrow on the canvas. Two: the learner paints the shadow with the lasso or the brush. Three: the answer is revealed on top of the painting, with green for matched, red for missed and blue for extra, plus an F1 score. Four, for group B only: a reason in plain words, a part-by-part view and one retry. Group A sees the score, the overlay and the answer. After five rounds comes the Test: three new lights, painted without any help, always on the same fixed reference face, so scores are comparable.

## 7. How the reference shadow is computed

Now the key functions. The engine takes the light, a height map, a normal map and part labels. All of these come from Unity once, for the fixed VRoid face. Step one is form shadow: where the surface turns away from the light. The normal map decides, with a threshold of 0.62 times one minus the intensity. Step two is cast shadow: from each pixel we march a ray toward the light across the height map; if the ray hits something, the pixel is in shadow. Step three merges both into one signed field F, which is smoothed and cut into editable polygons for the face, the neck and the hair. No 3D renderer runs at play time, so the shadow follows the dial in real time. Let me make the cast term concrete with a small example.

## 8. Cast shadow: march a ray toward the light

For every pixel we march toward the light in steps of 2 pixels, up to about 70. At step s the ray is at height h plus s times tan of the elevation, plus 1. If the terrain there is higher than the ray, the pixel is blocked. Here the ground has height 20 and a wall has height 60, and the light comes from the right at 45 degrees. From x equals 120, the ray reaches the wall at height 52, which is below 60, so the cast value is plus 8 and the pixel is in shadow. From x equals 100, the ray is already at 71 when it reaches the wall, so it passes over. The shadow runs from x equals 113 to 149, which is the height gap, 40, divided by tan 45 degrees. A lower sun gives a longer shadow.

## 9. Both terms on one row through the face

Now both terms on one row through the face. The face is a half-ellipsoid: height 115 at the centre, radius 100. The light comes from the upper right at 45 degrees, intensity 0.7. At minus 80, the surface turns away from the light, the form term is plus 8.5, so it is shadow. At minus 50 and plus 50 both terms are negative, so those pixels are lit. F is the larger of the two terms, and F above zero is shadow. On this row the shadow covers minus 100 to minus 64. After this we smooth F inside each part, cap the face shadow, drop tiny pieces and trace polygons.

## 10. Demo: five things to see

Now the demo, in five steps. One: I turn the dial, and the light arrow and the reference shadow follow it. Two: I play a round, paint a shadow with the lasso, and reveal the overlay and the score. Three: I read the explanation and use the retry; the coach only cites facts the engine gave it. Four: I bring a new character, either by uploading a picture or by generating one from a sketch, and practise on it. Five: I ask for the coach's pick, which chooses the next light from the learner's history. If the live demo fails on the day, I will describe these steps over the slides that follow.

## 11. New characters get an estimated shadow

This is the second idea, AI that stays in its place. A learner can upload a picture or generate a character from a sketch. rembg cuts the character out, SAM 3 finds the face, neck and hair, and we build an estimated height map: a dome, like half an ellipsoid, rising from the outline toward the centre, plus a small bump at the nose. Then the same engine runs. This lets any face the learner likes become a practice target. But I want to be honest about the cost. There is no real depth, so the nose and cheek relief are missing, and face F1 drops to 0.64 to 0.70, compared with 0.78 to 0.79 on faces with real depth. So uploaded and generated faces are practice only, never scored, and the hair is only a rough estimate. Only the fixed VRoid reference face is scored.

## 12. The coach may only use facts the engine produced

The coach is the other AI part. After a round, the engine produces facts: the score, which regions were missed or extra, and the light. The coach, Claude Haiku 5.5, writes an explanation from those facts only. Then a program checks the answer: every number in it must appear in the facts, and the verdict wording, in English, Chinese or Japanese, must agree with the score. If the check fails, the coach retries once; if it fails again, the system falls back to a rule-based reason, so the learner never sees an explanation that failed the check. The coach's pick is a second use: for group B, it chooses the next light from the learner's history. In study mode it is switched off, so it does not confound the comparison. Later I will show how well this check actually works, including where it does not.

## 13. Engine against Unity ray-cast truth

Now the evaluation. First, the engine against real shadows: we render ground truth with ray casting in Unity and compare, with a tolerance of 6 pixels, averaged over the lights at eight azimuths, on two VRoid faces. On faces with real depth and normals, the 3D route reaches face F1 of 0.78 to 0.79 and neck F1 of 0.98 to 0.99. Precision is 0.96 and recall 0.70 to 0.73: what the engine draws is right, but it misses about a third of the real shadow. On the upload route, face F1 is 0.64 to 0.70. The face cut-out is accurate, with IoU about 0.95, so the error comes from the dome height having no nose or cheek relief. Tuning parameters gained only 0.01 to 0.02. And at elevation 55 degrees, every route is about 0.5, because the shadow is so small that a few pixels of error cost a lot.

## 14. The upload route works for some lights and fails for others

The average hides a lot, so here are two lights on the same face at elevation 20 degrees. Purple is where the engine and the real shadow agree, red is real shadow the engine missed, and blue is extra shadow the engine drew. With the light from the upper right, 315 degrees, even the upload route is good, F1 0.85, close to the 3D route at 0.93. With the light at 45 degrees, the 3D route is still excellent at 0.96, but the upload route falls to 0.46, with large red and blue regions. Across the eight azimuths, the upload route ranges from 0.43 to 0.85, while the 3D route stays between 0.82 and 0.96. This is why uploaded and generated faces are practice only and are never scored.

## 15. Coach stress test: 1,000 synthetic cases

Second, the coach. We ran 1,000 synthetic cases through it, with Claude Haiku 5.5 as the coach and a separate judge, Claude Sonnet 5.5, in English, Chinese and Japanese. The program check fired on only 1 of 1,000 answers, and no answer had to be thrown away after the retry. On planted errors, the check caught all 106 of 106, so it works when something is clearly wrong. But the judge still found 2.2 percent of sentences, 121 of 5,401, that the engine facts do not support, and 11.6 percent of answers had at least one such sentence. So the check is a safety net, not a guarantee. Separately, 60.7 percent of English answers exceeded the word limit. These are synthetic cases with no learners, so they tell us about the coach's behaviour, not about learning.

## 16. Study design: does explained feedback help?

Third, the study. We compare two groups. Group A gets basic feedback: the score, the coloured overlay and the answer. Group B gets everything in A, plus the light arrow, a plain reason, a part view and one retry. Both groups then take an unaided Test: three unseen lights, painted without help, always on the fixed reference face. In study mode, uploads, generation and the coach's pick are switched off, so only the reference face is used. I have to be clear about two things: there are no participant results yet, and group B differs from A in many features at once, so a difference would show that the whole bundle helps, not which part. That is why this is a design, not a claim.

## 17. What we can and cannot claim

Here is what we can and cannot claim. For the reference: the 3D route misses about a third of the real shadow, we measured on only two VRoid faces, and hair is a rough estimate. For the AI parts: the upload route is practice only, because its F1 is 0.64 to 0.70 and unstable across lights; the coach still has 2.2 percent unsupported sentences and often runs too long; and we tested it on synthetic cases, not learners. For learning: no participant results yet, group B bundles several features, and a short session cannot show a long-term effect. So the claim we can make today is that a checked reference shadow and a grounded coach exist and work as measured. Whether they teach better is the open question.

## 18. What comes next

Next steps. One: run the study, group A against group B, with the unaided Test on unseen lights. Two: better depth for uploaded characters, by estimating depth and normals so the nose and cheek relief come back. Three: a tighter coach, with shorter answers and a check that also catches the kinds of sentences the judge flagged. Four: ground truth on more characters, including hand-drawn ones, before we ever score them. If the study shows that explained feedback helps, the same pattern could carry over to other drawing skills where there is a physical reference.

## 19. From why to what is next

To summarise along the storyline. Why: shadows are hard to learn without a reference. Problem: learners cannot check a shadow against the light. What is new: a physics reference, AI that stays grounded in engine facts, and paint first, then reveal. How it works: an iPad page, a laptop engine, SAM 3 for new characters and a checked coach. What it achieves: face F1 of 0.78 to 0.79 against real 3D shadows, and a coach with 2.2 percent unsupported sentences on a thousand synthetic cases. What is next: run the study, improve depth for uploads and tighten the coach. Thank you, I am happy to take questions.

