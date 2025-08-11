function J = compute_objective(Y_flat, X, P, beta, N, k, D)
    Y = reshape(Y_flat, k, D);
    J_dist = 0; J_entropy = 0;
    for i = 1:N
        for j = 1:k
            dist = norm(X(i,:) - Y(j,:))^2;
            J_dist = J_dist + (1/N) * P(i,j) * dist;
            J_entropy = J_entropy + (1/N) * P(i,j) * log(P(i,j) + eps);
        end
    end
    J = J_dist + (1/beta) * J_entropy;
end

% Constraint function
function [c, ceq] = centroid_separation(Y_flat, k, D, min_dist)
    Y = reshape(Y_flat, k, D);
    c = [];
    for i = 1:k-1
        for j = i+1:k
            dist = norm(Y(i,:) - Y(j,:))^2;
            c = [c; min_dist^2 - dist]; % dist >= min_dist
        end
    end
    ceq = [];
end