using LinearAlgebra
using ForwardDiff
using NLsolve


function LdMP(L,h)
	Ld(q0,q1) = h*L((q0+q1)./2,(q1-q0)./h)
	return Ld
end


function DELSolve(Ld,q0,q1)
    q2guess = 2*q0-q1
	
    function DELObjective!(F,q2)
		F.=ForwardDiff.gradient(q1->Ld(q0,q1)+Ld(q1,q2),q1)
	end
	
	dDELObjective = OnceDifferentiable(DELObjective!, q2guess, similar(q2guess); autodiff = :forward)
	
	sol = nlsolve(dDELObjective,q2guess)
	
	c_num = cond(dDELObjective.DF)
	
    return sol, c_num
end

function DELSolve(Ld,q0,q1,steps)

    trj = zeros((size(q0)[1],steps+1))
    trj[:,1]=q0
    trj[:,2]=q1
	c = zeros(steps+1) # condition number
    
    for j = 1:steps-1
		sol, c_num = DELSolve(Ld,trj[:,j],trj[:,j+1])
        trj[:,j+2] = sol.zero
		c[j+2] = c_num
    end
    
    return trj, c
end

function ConjugateMomenta_p0(Ld,q0,q1)
    return -ForwardDiff.gradient(q0->Ld(q0,q1),q0)
end

function ConjugateMomenta_p1(Ld,q0,q1)
    return ForwardDiff.gradient(q1->Ld(q0,q1),q1)
end

function Step1(Ld,q0,p0)
    q1guess = q0
    objective = q1 -> p0-ConjugateMomenta_p0(Ld,q0,q1)
    return nlsolve(objective,q1guess,autodiff =:forward)
end

function ComputeTrajectory(Ld,q0,p0,steps)
    q1 = Step1(Ld,q0,p0).zero
    return DELSolve(Ld,q0,q1,steps)
end


### degenerate Lagrangians linear in velocities

function InitMomentum_lin(L,q0)
    qdot = zeros(size(q0))
    p0=ForwardDiff.gradient(qdot->L(q0,qdot),qdot)
    return p0
end

function ComputeTrajectory_lin(L,Ld,q0,steps)
    p0 = InitMomentum_lin(L,q0)
    return ComputeTrajectory(Ld,q0,p0,steps)
end


