
function ReToC(q)
    dim = Int(size(q)[1]/2)
    return q[1:dim].+q[dim+1:end]*im
end

function CToRe(Psi)
    return [real(Psi);imag(Psi)]
end


function Evolution_Complex(LReal,LdReal,Psi0::Vector{ComplexF64},steps)
	q0=CToRe(Psi0)
    QTrj, c = ComputeTrajectory_lin(LReal,LdReal,q0,steps)
    return mapslices(ReToC,QTrj,dims=1), c
end


function abToPsi(ab::Vector{ComplexF64})
	d = Int(length(ab)/2)
	return kron(ab[1:d],ab[d+1:end])
end

function ConstructLLdSep(L,h)

	LReal(q,qdot) = real(L(ReToC(q),ReToC(qdot)))
	
	Ld = LdMP(LReal,h)
	
	function LSep(abReal,abdotReal)
		
		ab = ReToC(abReal)
		abdot = ReToC(abdotReal)
		dd=length(ab)
		d = Int(dd/2)
		a = ab[1:d]
		b = ab[d+1:end]
		adot = abdot[1:d]
		bdot = abdot[d+1:end]
		Psi = kron(a,b)
		Psidot = kron(a,bdot)+kron(adot,b)

		return LReal(CToRe(Psi),CToRe(Psidot))
	end
	
	LSep_d = LdMP(LSep,h)
	
	function LdSep(ab0Real,ab1Real)
		
		ab0 = ReToC(ab0Real)
		ab1 = ReToC(ab1Real)
		dd=length(ab0)
		d = Int(dd/2)
		a0 = ab0[1:d]
		b0 = ab0[d+1:end]
		a1 = ab1[1:d]
		b1 = ab1[d+1:end]
		Psi0 = kron(a0,b0)
		Psi1 = kron(a1,b1)

		return Ld(CToRe(Psi0),CToRe(Psi1))
	end
	
	return LReal, LSep, Ld, LSep_d, LdSep
	
end


function Evolutions(L,h)

	LReal, LSep, Ld, LSep_d, LdSep = ConstructLLdSep(L,h)
	
	function SE_Evolution(Psi0::Vector{ComplexF64},steps::Int)
		return Evolution_Complex(LReal,Ld,Psi0,steps)
	end
	
	function dSSE_Evolution(ab0::Vector{ComplexF64},steps::Int)
		return Evolution_Complex(LSep,LdSep,ab0,steps)
	end
	
	function SSE_Evolution(ab0::Vector{ComplexF64},steps::Int)
		return Evolution_Complex(LSep,LSep_d,ab0,steps)
	end
	
	return SE_Evolution, SSE_Evolution, dSSE_Evolution
	
end
