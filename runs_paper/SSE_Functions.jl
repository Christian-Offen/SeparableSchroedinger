using LinearAlgebra
using Plots

# check self-adjointness
HermitianTest(H)=maximum(abs.(H - transpose(conj(H))))

# Schroedinger evolution
SE(H,Psi,t) = exp(-im/hbar*H*t)*Psi

# generate random Hermitian operator
function randH(dim)
    HQ=rand(dim,dim).+rand(dim,dim)*im
    return 1/2*(HQ + transpose(conj(HQ)))
end

# generate random Hermitian operator to a specified random state
function randH(rng,dim)
    HQ=rand(rng,dim,dim).+rand(rng,dim,dim)*im
    return 1/2*(HQ + transpose(conj(HQ)))
end

############# Separable Schroedinger equation #####################

# convert a1,...,aN to Psi
function AtoPsi(A::Matrix{ComplexF64})

    NQubits = size(A)[2]
    AVec=[A[:,j] for j in range(1,NQubits)]
    Psi=1
    for j=1:NQubits
        Psi=kron(Psi,AVec[j])
    end
    return Psi
end


# reduce_left(H:HA otimes HB -> HA otimes HB,a) = Ha : HB -> HB
function reduce_left(H,a)

    dimA = length(a)
    dimB = Int(size(H)[1]/dimA)

    # basis of Hilbert spaces

    eMatrix=Matrix(1I,dimA,dimA)
    fMatrix=Matrix(1I,dimB,dimB)

    e=[eMatrix[:,j] for j in range(1,dimA)] # basis for HA
    f=[fMatrix[:,j] for j in range(1,dimB)] # basis for HB

    function H_index(ij,kl)
        i,j = ij
        k,l = kl
        return dot(kron(e[i],f[j]),H*kron(e[k],f[l]))
    end

    # partially reduced operators
    HaJL(a,j::Int,l::Int) = sum([H_index((i,j),(k,l))*conj(a[i])*a[k] for i=1:dimA, k=1:dimA])
    return [HaJL(a,j,l) for j=1:dimB, l=1:dimB]

end

# reduce_left(H:HA otimes HB -> HA otimes HB,b) = Hb : HA -> HA
function reduce_right(H,b)

    dimB = length(b)
    dimA = Int(size(H)[1]/dimB)

    # basis of Hilbert spaces

    eMatrix=Matrix(1I,dimA,dimA)
    fMatrix=Matrix(1I,dimB,dimB)

    e=[eMatrix[:,j] for j in range(1,dimA)] # basis for HA
    f=[fMatrix[:,j] for j in range(1,dimB)] # basis for HB

    function H_index(ij,kl)
        i,j = ij
        k,l = kl
        return dot(kron(e[i],f[j]),H*kron(e[k],f[l]))
    end

    # partially reduced operators
    HbIK(b,i::Int,k::Int)=sum([H_index((i,j),(k,l))*conj(b[j])*b[l] for j=1:dimB, l=1:dimB])
    return [HbIK(b,i,k) for i=1:dimA, k=1:dimA]
    
end
        

# reduced operator Hk : Ha_k -> Ha_k
function Hk(H,A,k)
    NQubits = size(A)[2]
    Hred = H    
    for j=1:k-1
        Hred = reduce_left(Hred,A[:,j])
    end
    
    for j=NQubits:-1:k+1
        Hred = reduce_right(Hred,A[:,j])
    end
    return Hred
end
    
    

function PartialFlow(H,k,A,dt)
    
    Hred = Hk(H,A,k)
    return exp(-im/hbar*dt*Hred)*A[:,k]
end


# Lie-Trotter
function LieTrotterSplittingSSE(H,A,dt)
    
    NQubits = size(A)[2]
    
    for k=1:NQubits
        A[:,k] = PartialFlow(H,k,A,dt)
    end
    
    return A
    
end

function LieTrotterSplittingSSE(H,A,dt,NoSteps)

    for j=1:NoSteps
        A=LieTrotterSplittingSSE(H,A,dt)
    end
    return A
end


function SSEEvolutionLieTrotter(H,A0,dt,NoSteps)
    
    A = deepcopy(A0)
    dim = size(A)[1]^size(A)[2]
    Psi = zeros(ComplexF64,(dim,NoSteps+1))
    Psi[:,1] = AtoPsi(A)
    Aall = zeros(ComplexF64,(NoSteps+1,size(A)[1],size(A)[2])) 
    Aall[1,:,:] = A

    for j=1:NoSteps
        A=LieTrotterSplittingSSE(H,A,dt)
        Psi[:,j+1] = AtoPsi(A)
        Aall[j+1,:,:] = A
    end
    return Psi,Aall
end

# Strang
function StrangSplittingSSE(H,A,dt)
    
    NQubits = size(A)[2]
    
    for k=1:NQubits
        A[:,k] = PartialFlow(H,k,A,dt/2)
    end

    for k=NQubits:-1:1
        A[:,k] = PartialFlow(H,k,A,dt/2)
    end
    
    return A
    
end

function StrangSplittingSSE(H,A,dt,NoSteps)

    for j=1:NoSteps
        A=StrangSplittingSSE(H,A,dt)
    end
    return A
end


function SSEEvolutionStrang(H,A0,dt,NoSteps)
    
    A = deepcopy(A0)
    dim = size(A)[1]^size(A)[2]
    Psi = zeros(ComplexF64,(dim,NoSteps+1))
    Psi[:,1] = AtoPsi(A)
    Aall = zeros(ComplexF64,(NoSteps+1,size(A)[1],size(A)[2])) 
    Aall[1,:,:] = A

    for j=1:NoSteps
        A=StrangSplittingSSE(H,A,dt)
        Psi[:,j+1] = AtoPsi(A)
        Aall[j+1,:,:] = A
    end
    return Psi,Aall
end


######## Bloch Sphere ######################


# Pauli matrices

sigma0 = Matrix((1.0+0.0im)I, 2, 2)
sigmaX = [0. 1+0.0im; 1 0]
sigmaY = [0 -im; im 0.]
sigmaZ = [1.0+0.0im 0; 0 -1];

function tensorpower(A,n::Int)
    An = 1
    for j=1:n
        An = kron(A,An)
    end
    return An
end

# Bloch vector of kth qubit for state Psi
function BlochVec(state::Vector{ComplexF64},k::Int)
    
    NQubitsFloat = log(2,length(state))
    
    if !(NQubitsFloat-floor(NQubitsFloat) == 0)
        throw("Bloch vector computation not implemented for dimQubit != 2")
    end
    
    NQubits = Int(NQubitsFloat)
    
    Sigma0Left = tensorpower(sigma0,k-1)
    Sigma0Right = tensorpower(sigma0,NQubits-k)
    OX = kron(Sigma0Left,kron(sigmaX,Sigma0Right))
    OY = kron(Sigma0Left,kron(sigmaY,Sigma0Right))
    OZ = kron(Sigma0Left,kron(sigmaZ,Sigma0Right))
    
    rx = dot(state,OX*state)
    ry = dot(state,OY*state)
    rz = dot(state,OZ*state)
    
    return real([rx;ry;rz])
    
end

# all Bloch vectors of qubits a state
function BlochVec(state::Vector{ComplexF64})
    
    NQubits = Int(floor(log(2,length(state))))
    
    R = zeros((3,NQubits))
    for k=1:NQubits
        R[:,k] = BlochVec(state,k)
    end
    
    return R
end

# Bloch vector of projection operator of a single qubit
function BlochVec(rho::Matrix{ComplexF64})
    
    rx = tr(rho*sigmaX)
    ry = tr(rho*sigmaY)
    rz = tr(rho*sigmaZ)
    
    return real([rx;ry;rz])
end

function BlochCollect(states::Matrix{ComplexF64})
    
    NQubits = Int(floor(log(2,size(states)[1])))
    NStates = size(states)[2]
    BlochCollection = zeros((3,NQubits,NStates))
    for j=1:NStates
        BlochCollection[:,:,j] = BlochVec(states[:,j])
    end
    
    return BlochCollection
end
    

# plot Bloch sphere
function PlotBlochSphere!(;camera=(45,45))
	X(r,theta,phi) = r * sin(theta) * sin(phi)
	Y(r,theta,phi) = r * sin(theta) * cos(phi)
	Z(r,theta,phi) = r * cos(theta)

	thetas = range(0, stop=2*pi,   length=200)
	phis   = range(0, stop=pi, length=200)

	xs = [X(1, theta, phi) for theta in thetas, phi in phis] 
	ys = [Y(1, theta, phi) for theta in thetas, phi in phis]
	zs = [Z(1, theta, phi) for theta in thetas, phi in phis];

	plot!(xs, ys, zs, color=:gray,alpha=0.1,label="")
	plot!(camera = camera)

end


function PlotQubitsBloch(evBloch; plotArgs=Dict())
    NQubits = size(evBloch)[2]
    myplot=plot(evBloch[1,1,:],evBloch[2,1,:],evBloch[3,1,:],label="Qb1",xlabel=L"σ_x",ylabel=L"σ_y",zlabel=L"σ_z";plotArgs...)
    for k=2:NQubits
        lbl = "Qb"*string(k)
        plot!(evBloch[1,k,:],evBloch[2,k,:],evBloch[3,k,:],label=lbl;plotArgs...)
    end
    scatter!(evBloch[1,:,1],evBloch[2,:,1],evBloch[3,:,1],color="black",label="")
    return myplot
end

function PlotQubitsBloch!(evBloch; plotArgs=Dict())
    NQubits = size(evBloch)[2]
    myplot=plot!(evBloch[1,1,:],evBloch[2,1,:],evBloch[3,1,:],label="Qb1";plotArgs...)
    for k=2:NQubits
        lbl = "Qb"*string(k)
        plot!(evBloch[1,k,:],evBloch[2,k,:],evBloch[3,k,:],label=lbl;plotArgs...)
    end
    scatter!(evBloch[1,:,1],evBloch[2,:,1],evBloch[3,:,1],color="black",label="")
    return myplot
end




################ ladder operator ########################

# ladder operator
function JplusLadder(j)
	Jplus = diagm(-1 => [sqrt((j-m)*(j+m+1)) for m = -j:1:j-1]).+0.0im; # ladder operator	
	return Jplus
end

# create matrix of Hamiltonian operator to coupled ladder operators
function HLadder(j,eta)
    
    # j = angular momentum and spin quantum numbers
    # eta = coupling strengths of the form Array{ComplexF64, NQubits}(undef, Iterators.repeated(2,NQubits)...) 
    
    NQubits = round(Int,log2(length(eta)))
    dimQubit= round(Int,2*j+1)
    dim = dimQubit^NQubits
    
    Jplus = JplusLadder(j)
    IdQ=Matrix(I,(dimQubit,dimQubit));
    
    # create matrix of Hamiltonian operator to coupled ladder operators
    H = zeros((dim,dim)).+0.0im
    for k in Iterators.product((Iterators.repeated(1:2,NQubits))...)
        k0 = k .-1
        JplusK = 1 + 0.0im

        for l = 1:NQubits
            JplusK = kron(JplusK,Jplus^k0[l]) # apply kronecker products from the right
        end

        H += eta[k...]*JplusK + transpose(conj(eta[k...]*JplusK))
    
    end
    
    return H
end

# compute point on Poincare sphere / Ladder operator
function PoincareRep(j,n,Psi)

    # j = angular momentum and spin quantum number
    # n = qubit number
    # Psi = state of quantum system
    
    dimQubit= round(Int,2*j+1)
    dim = length(Psi)
    NQubits = Int(round(log(dimQubit,dim)))
    
    Jplus=JplusLadder(j)
    Jminus = conj(transpose(Jplus))
    Jx = 1/2*(Jplus+Jminus);
    Jy = (Jplus-Jminus)/(2im)
    Jz = (Jx*Jy-Jy*Jx)/(1im)
    
    IdQ=Matrix(I,(dimQubit,dimQubit));
    rInd = NQubits-n
    lInd = n-1
    
    function JExtend(J)
        JEx = J;    
        for i=1:rInd
            JEx = kron(JEx,IdQ)
        end
        for i=1:lInd
            JEx = kron(IdQ,JEx)
        end
        return JEx
    end
    
    JxE = JExtend(Jx)
    JyE = JExtend(Jy)
    JzE = JExtend(Jz)
    
    px = dot(Psi,JxE*Psi)
    py = dot(Psi,JyE*Psi)
    pz = dot(Psi,JzE*Psi)
    
    return real([px;py;pz])
    
end

# Prepare for plot using PlotBlochSphere
function PoincareCollect(j,states::Matrix{ComplexF64})
    
    dimQubit= round(Int,2*j+1)
    dim = size(states,1)
    NQubits = Int(round(log(dimQubit,dim)))
    NStates = size(states,2)
    
    PoincareCollection = zeros((3,NQubits,NStates))
    for i=1:NQubits
        PoincareCollection[:,i,:] = mapslices(Psi->PoincareRep(j,i,Psi),states,dims=1)
    end
    
    return PoincareCollection
end

###################
