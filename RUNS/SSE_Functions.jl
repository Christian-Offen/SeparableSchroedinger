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

function LieTrotterSplittingSSE(H,A,dt)
    
    NQubits = size(A)[2]
    Anew = zeros(ComplexF64,size(A))
    
    for k=1:NQubits
        Anew[:,k] = PartialFlow(H,k,A,dt)
    end
    
    return Anew
    
end

function LieTrotterSplittingSSE(H,A,dt,NoSteps)

    for j=1:NoSteps
        A=LieTrotterSplittingSSE(H,A,dt)
    end
    return A
end


function SSEEvolutionLieTrotter(H,A,dt,NoSteps)
    
    dim = size(A)[1]^size(A)[2]
    Psi = zeros(ComplexF64,(dim,NoSteps+1))
    Psi[:,1] = AtoPsi(A)

    for j=1:NoSteps
        A=LieTrotterSplittingSSE(H,A,dt)
        Psi[:,j+1] = AtoPsi(A)
    end
    return Psi
end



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


function PlotQubitsBloch(evBloch)
    NQubits = size(evBloch)[2]
    myplot=plot(evBloch[1,1,:],evBloch[2,1,:],evBloch[3,1,:],label="Qb1",xlabel="σ_x",ylabel="σ_y",zlabel="σ_z")
    for k=2:NQubits
        lbl = "Qb"*string(k)
        plot!(evBloch[1,k,:],evBloch[2,k,:],evBloch[3,k,:],label=lbl)
    end
    return myplot
end

function PlotQubitsBloch!(evBloch)
    NQubits = size(evBloch)[2]
    myplot=plot!(evBloch[1,1,:],evBloch[2,1,:],evBloch[3,1,:],label="Qb1")
    for k=2:NQubits
        lbl = "Qb"*string(k)
        plot!(evBloch[1,k,:],evBloch[2,k,:],evBloch[3,k,:],label=lbl)
    end
    return myplot
end
