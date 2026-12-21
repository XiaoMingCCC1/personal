function [varargout]=surfaceplot(faces,vertices,vin,nodes,radius,isgpu)
if nargin<6 || isempty(isgpu)
    isgpu=false;
end
% Define the radius of the smoothing kernel
if nargin<5 || isempty(radius)
    radius = 4; % replace with your desired radius
end
if nargin<3 || isempty(vin)
    vin = ones(size(vertices,1),1); % replace with your desired radius
end
if isgpu
    faces=gpuArray(faces);
    vertices=gpuArray(vertices);
    vin=gpuArray(vin);
    if nargin>3
        nodes=gpuArray(nodes);
        radius=gpuArray(radius);
    end
end

if size(vin,1)~=size(vertices)
    % Compute the distance between the ChannelPosition and the Nodes
    distances = pdist2( vertices,nodes);

    % Compute the weights of the smoothing kernel
    weights = exp(-(distances.^2)/(2*radius^2));

    % Normalize the weights
    weights = weights./sum(weights,2);

    % Compute the smoothed value at the ChannelPosition
    v = weights*vin(:,1);
    if isempty(find(isnan(vin(:,1)),1))&&~isempty(find(isnan(v),1))
        warning('has missing value, enlarge your radius or use leadfield to smooth')
    end
else
    v=vin;
end


% figure(1);clf;hold on
if nargout<2


    % v(v<mu-3*sigma)=mu-3*sigma;
    % v(v>mu+3*sigma)=mu+3*sigma;

    p=patch('Faces',faces,'Vertices',vertices,'FaceColor','flat','FaceAlpha',0.9,'EdgeColor','none','FaceVertexCData',v(:,1));%'FaceColor','interp','EdgeAlpha',1
    axis equal

    sigma=std(v);
    mu=mean(v);
    colormap("parula");%colormap(get_colormap(v))%
    colorbar
    % if sigma>0
    %     % colormap(turbo)% colormap(flip(hot))
    %     % clim(gather([mu-3*sigma,mu+3*sigma]));
    %     clim(gather([mu-1*sigma,mu+1*sigma]));
    % end
    box off
    axis off

    if size(vin,2)>1
        for i=1:size(vin,2)
            if size(vin,1)~=size(vertices)
                v=gather(weights*vin(:,i));
            else
                v=gather(vin(:,i));
            end
            set(p,'FaceVertexCData',gather(v));
            sigma=std(v);
            mu=mean(v);
            if sigma~=0
                clim([mu-3*sigma,mu+3*sigma]);
            end
            pause(0.2)
        end
    end


end

if nargout==0
    varargout={};
end

if nargout==1
    varargout{1}=p;
else
    varargout{1}=[];
end
if nargout>=2
    if size(vin,2)==1
        varargout{2}=v;
    else
        varargout{2}=[];
    end
end

end

















