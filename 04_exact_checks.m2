matTrace = X -> sum(numrows X, i -> X_(i,i));
squareResidual = X -> (I := id_((ring X)^(numrows X)); Y := X - (matTrace X / numrows X) * I; Y2 := Y^2; Y2 - (matTrace Y2 / numrows X) * I);
skewFactor = (P,n,k) -> (H := mutableMatrix(P,n,n); j0 := k * binomial(n,2); scan(n, i -> scan(i+1..n-1, j -> (H_(i,j) = P_j0; H_(j,i) = -P_j0; j0 = j0+1))); matrix H);
coords = (R,n) -> matrix table(n,n,(i,j) -> R_(n*i+j));
genericRank = X -> rank jacobian ideal flatten entries X;
derivationBlock = (J,f) -> (v := flatten entries vars ring J; last coefficients matrix{flatten apply(v, u -> apply(v, w -> (w*diff(u,f)) % J))});
symmetryDimension = J -> (B := fold((U,V) -> U || V, apply(flatten entries mingens J, f -> derivationBlock(J,f))); numcols B - rank B);

-- (3,3): the two cubics
R33 = QQ[x_0..x_8, MonomialOrder => GRevLex];
X33 = coords(R33,3);
J33 = ideal(det X33, det(X33+transpose X33));
(dim(R33/J33), degree(R33/J33), isPrime J33)
symmetryDimension J33

-- (4,2): the 15 quadrics
R42 = QQ[x_0..x_15, MonomialOrder => GRevLex];
X42 = coords(R42,4);
J42 = ideal squareResidual X42;
(dim(R42/J42), degree(R42/J42), numcols mingens J42)
elapsedTiming isPrime J42
P42 = QQ[a_0..a_11];
Q42 = skewFactor(P42,4,0) * skewFactor(P42,4,1);
phi42 = map(P42,R42,flatten entries Q42);
(phi42(gens J42) == 0, genericRank Q42)

-- (4,3): quartics and exact pullback
hodge4 = K -> matrix {{0,K_(2,3),-K_(1,3),K_(1,2)},{-K_(2,3),0,K_(0,3),-K_(0,2)},{K_(1,3),-K_(0,3),0,K_(0,1)},{-K_(1,2),K_(0,2),-K_(0,1),0}};
R43 = QQ[x_0..x_15, MonomialOrder => GRevLex];
X43 = coords(R43,4);
Z43 = (X43+transpose X43) * hodge4(X43-transpose X43);
J43 = ideal squareResidual Z43;
(dim(R43/J43), degree(R43/J43), numcols mingens J43)
elapsedTiming isPrime J43
P43 = QQ[a_0..a_17];
Q43 = skewFactor(P43,4,0) * skewFactor(P43,4,1) * skewFactor(P43,4,2);
phi43 = map(P43,R43,flatten entries Q43);
(phi43(gens J43) == 0, genericRank Q43)
symmetryDimension J43

-- (5,2): cubic ideal and resolution
R52 = QQ[x_0..x_24, MonomialOrder => GRevLex];
X52 = coords(R52,5);
e152 = matTrace X52 / 2;
e252 = (e152^2 - matTrace(X52^2)/2)/2;
J52 = ideal(X52^3 - e152*X52^2 + e252*X52);
(dim(R52/J52), degree(R52/J52), numcols mingens J52)
P52 = QQ[a_0..a_19];
Q52 = skewFactor(P52,5,0) * skewFactor(P52,5,1);
phi52 = map(P52,R52,flatten entries Q52);
(phi52(gens J52) == 0, genericRank Q52)
q52 = {8,-14,20,25,14,31,-24,-6,27,28,4,-15,18,7,1,0,16,-16,-10,-24,5,-8,-6,-3,12};
ev52 = map(QQ,R52,q52);
(ev52(gens J52) == 0, rank ev52(jacobian J52), ev52(e252*(e152^2-4*e252)) != 0)
resolution52 = res coker gens J52;
betti resolution52

-- (6,2): exact Jacobian check from the cubic model
R62 = QQ[x_0..x_35, MonomialOrder => GRevLex];
X62 = coords(R62,6);
e162 = matTrace X62/2;
e262 = (e162^2-matTrace(X62^2)/2)/2;
e362 = (e262*e162-e162*matTrace(X62^2)/2+matTrace(X62^3)/2)/3;
J62 = ideal(X62^3-e162*X62^2+e262*X62-e362*id_(R62^6));
q62 = {14,-34,12,-46,-18,13,-18,36,-42,7,-43,21,12,-56,41,-36,22,-17,-8,-57,21,-21,52,-39,4,-13,10,-1,-32,2,38,-2,32,-26,-28,40};
ev62 = map(QQ,R62,q62);
disc62 = e162^2*e262^2-4*e262^3-4*e162^3*e362-27*e362^2+18*e162*e262*e362;
(ev62(gens J62) == 0, rank ev62(jacobian J62), ev62(disc62) != 0)

-- (4,4) and (6,3): exact pullbacks after diagonalizing the first two factors' product.
e3 = X -> ((matTrace X)^3-3*(matTrace X)*(matTrace(X^2))+2*matTrace(X^3))/6;
equation44 = X -> (e3 X)^2-(matTrace X)^2*det X;
P44 = QQ[a_0..a_11,l_0..l_1];
D44 = diagonalMatrix apply(4,i -> P44_(12+i//2));
Q44 = D44 * skewFactor(P44,4,0) * skewFactor(P44,4,1);
assert(equation44 Q44 == 0);

P63 = QQ[a_0..a_14,l_0..l_2,t];
D63 = diagonalMatrix apply(6,i -> P63_(15+i//2));
Q63 = D63 * skewFactor(P63,6,0);
pencil63 = det(Q63+transpose Q63+t*(Q63-transpose Q63), Strategy => Cofactor);
(c0,c2,c4,c6) = toSequence apply({0,2,4,6},k -> coefficient(t^k,pencil63));
assert(c4^2-4*c2*c6-8*c0*c6-2*c0*c4+c0^2 == 0);
