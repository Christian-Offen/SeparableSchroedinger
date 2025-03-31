using LinearAlgebra
using ForwardDiff
using NLsolve


function LdMP(L,h)
	Ld(q0,q1) = h*L((q0+q1)./2,(q1-q0)./h)
	return Ld
end


function DELSolve(Ld,q0,q1)
    q2guess = 2*q0-q1
    DELObjective(q2) = ForwardDiff.gradient(q1->Ld(q0,q1)+Ld(q1,q2),q1)
    return nlsolve(DELObjective,q2guess,autodiff = :forward)
end

function DELSolve(Ld,q0,q1,steps)

    trj = zeros((size(q0)[1],steps+1))
    trj[:,1]=q0
    trj[:,2]=q1
    
    for j = 1:steps-1        
        trj[:,j+2] = DELSolve(Ld,trj[:,j],trj[:,j+1]).zero
    end
    
    return trj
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
    QTrj = ComputeTrajectory(Ld,q0,p0,steps)
    return QTrj
end


